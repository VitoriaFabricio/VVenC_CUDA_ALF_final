/* -----------------------------------------------------------------------------
AlfGpuDerive.h  -  bit-exact luma filter derivation (Wiener solve + class merging)
                   shared by CPU (host emulation) and CUDA (device)

Reproduces, operation by operation and in the same float / double precision, the
encoder functions that dominate the ALF filter derivation of VVenC:
  EncAdaptiveLoopFilter::mergeClasses()          greedy merging of the 25 classes
  EncAdaptiveLoopFilter::deriveFilterCoeffs()    one Wiener filter per merged group
  EncAdaptiveLoopFilter::deriveCoeffQuant()      quantisation + coefficient refinement
  AlfCovariance::optimizeFilter / calculateError / gnsSolveByChol (Cholesky 13x13)
  AlfCovariance::calcErrorForCoeffs<>, calcDiffErrorForCoeffs<>
The parallel structure that is exploited on the GPU:
  * all candidate pairs (i, j) of one merging step are independent  (300 Cholesky solves in step 1)
  * the filters of all 25 "number of filters" hypotheses are independent (325 Wiener + quantisation)
The sequential part (argmin of the merging step, rate estimation, decisions) keeps
the CPU order (first strictly smaller cost wins).

Bit-exactness rules: VVenC builds this code without FMA contraction, so the CUDA
translation unit is compiled with --fmad=false; division and sqrt are IEEE rounded
(nvcc defaults -prec-div=true -prec-sqrt=true), float <-> double conversions are exact.
No VVenC headers are included.
------------------------------------------------------------------------------- */
#pragma once

#include "AlfGpuCore.h"
#include <cmath>
#include <cstring>

namespace alfgpu
{

static constexpr int kMergeMaxBins = 4;                       // AlfNumClippingValues
static constexpr int kNumPairs     = kNumClasses * ( kNumClasses - 1 ) / 2;   // 300
static constexpr int kNumHyp       = kNumClasses * ( kNumClasses + 1 ) / 2;   // 325 (numFilters, filtIdx) pairs
static constexpr double kDblMax    = 1.7976931348623157e+308;

// packed covariance of one class: E[nb][nb][13][13], y[nb][13], pixAcc, pad
ALFG_HD int covStride( int nb ) { return nb * nb * kNumCoeff * kNumCoeff + nb * kNumCoeff + 2; }

struct CovOne    // one packed covariance
{
  const float* p; int nb;
  ALFG_HD float E( int b0, int b1, int k, int l ) const { return p[( ( b0 * nb + b1 ) * kNumCoeff + k ) * kNumCoeff + l]; }
  ALFG_HD float y( int b, int k )                 const { return p[nb * nb * kNumCoeff * kNumCoeff + b * kNumCoeff + k]; }
  ALFG_HD float pixAcc()                          const { return p[nb * nb * kNumCoeff * kNumCoeff + nb * kNumCoeff]; }
};

struct CovPair   // AlfCovariance::add( lhs, rhs ), evaluated on access (same float additions)
{
  CovOne a, b; int nb;
  ALFG_HD float E( int b0, int b1, int k, int l ) const { return a.E( b0, b1, k, l ) + b.E( b0, b1, k, l ); }
  ALFG_HD float y( int bb, int k )                const { return a.y( bb, k ) + b.y( bb, k ); }
  ALFG_HD float pixAcc()                          const { return a.pixAcc() + b.pixAcc(); }
};

struct CovSel    // a covariance already restricted to one clip vector: E(clip[k], clip[l], k, l) = kE[k][l]
{
  float kE[kNumCoeff][kNumCoeff]; float ky[kNumCoeff]; float pix; int nb;
  ALFG_HD float E( int, int, int k, int l ) const { return kE[k][l]; }
  ALFG_HD float y( int, int k )             const { return ky[k]; }
  ALFG_HD float pixAcc()                    const { return pix; }
};

// ------------------------------------------------------------------ Cholesky (gnsCholeskyDec / back-substitutions / solveByChol<13>)
#define ALFG_REG     float( 0.0001 )
#define ALFG_REG_SQR float( 0.0000001 )

ALFG_HD int dCholeskyDec( const float in[kNumCoeff][kNumCoeff], float out[kNumCoeff][kNumCoeff] )
{
  for( int i = 0; i < kNumCoeff; i++ )
  {
    float invDiag = 0.0f;
    for( int j = i; j < kNumCoeff; j++ )
    {
      float scale = in[i][j];
      for( int k = i - 1; k >= 0; k-- ) scale -= out[k][j] * out[k][i];
      if( i == j )
      {
        if( scale <= ALFG_REG_SQR ) return 0;
        invDiag = float( 1.0 ) / ( out[i][i] = sqrtf( scale ) );
      }
      else
      {
        out[i][j] = scale * invDiag;
        out[j][i] = float( 0.0 );
      }
    }
  }
  return 1;
}

ALFG_HD void dTransBack( const float U[kNumCoeff][kNumCoeff], const float* rhs, float* x )
{
  x[0] = rhs[0] / U[0][0];
  for( int i = 1; i < kNumCoeff; i++ )
  {
    float sum = 0;
    for( int j = 0; j < i; j++ ) sum += x[j] * U[j][i];
    x[i] = ( rhs[i] - sum ) / U[i][i];
  }
}

ALFG_HD void dBack( const float R[kNumCoeff][kNumCoeff], const float* z, float* A )
{
  const int size = kNumCoeff - 1;
  A[size] = z[size] / R[size][size];
  for( int i = size - 1; i >= 0; i-- )
  {
    float sum = 0;
    for( int j = i + 1; j <= size; j++ ) sum += R[i][j] * A[j];
    A[i] = ( z[i] - sum ) / R[i][i];
  }
}

// solveByChol<13>; LHS is regularised in place when singular (as in VVenC, the caller sees the change)
ALFG_HD int dSolveByChol( float LHS[kNumCoeff][kNumCoeff], const float* rhs, float* x )
{
  float aux[kNumCoeff];
  float U[kNumCoeff][kNumCoeff];
  if( dCholeskyDec( LHS, U ) )
  {
    dTransBack( U, rhs, aux );
    dBack( U, aux, x );
    return 1;
  }
  for( int i = 0; i < kNumCoeff; i++ ) LHS[i][i] += ALFG_REG;
  if( !dCholeskyDec( LHS, U ) )
  {
    for( int i = 0; i < kNumCoeff; i++ ) x[i] = 0;
    return 0;
  }
  dTransBack( U, rhs, aux );
  dBack( U, aux, x );
  return 0;
}

// ------------------------------------------------------------------ AlfCovariance members, templated on the covariance view
template<class C>
ALFG_HD void dSetEyFromClip( const C& c, const int* clip, float kE[kNumCoeff][kNumCoeff], float* ky )
{
  for( int k = 0; k < kNumCoeff; k++ )
  {
    ky[k] = c.y( clip[k], k );
    for( int l = 0; l < kNumCoeff; l++ ) kE[k][l] = c.E( clip[k], clip[l], k, l );
  }
}

template<class C>
ALFG_HD float dCalcErrorCoef( const C& c, const int* clip, const float* coeff )
{
  float sum = 0;
  for( int i = 0; i < kNumCoeff; i++ ) sum += coeff[i] * c.y( clip[i], i );
  return c.pixAcc() - sum;
}

// AlfCovariance::calculateError( clip ) = optimizeFilter( clip, f, numCoeff )
template<class C>
ALFG_HD float dCalculateError( const C& c, const int* clip )
{
  float LHS[kNumCoeff][kNumCoeff], rhs[kNumCoeff], f[kNumCoeff];
  dSetEyFromClip( c, clip, LHS, rhs );
  dSolveByChol( LHS, rhs, f );
  return dCalcErrorCoef( c, clip, f );
}

template<class C>
ALFG_HD void dGetClipMax( const C& c, int* clip_max )
{
  for( int k = 0; k < kNumCoeff - 1; ++k )
  {
    clip_max[k] = 0;
    bool inc = true;
    while( inc && clip_max[k] + 1 < c.nb && c.y( clip_max[k] + 1, k ) == c.y( clip_max[k], k ) )
    {
      for( int l = 0; inc && l < kNumCoeff; ++l )
        if( c.E( clip_max[k], 0, k, l ) != c.E( clip_max[k] + 1, 0, k, l ) ) inc = false;
      if( inc ) ++clip_max[k];
    }
  }
  clip_max[kNumCoeff - 1] = 0;
}

template<class C>
ALFG_HD void dReduceClipCost( const C& c, int* clip )
{
  for( int k = 0; k < kNumCoeff - 1; ++k )
  {
    bool dec = true;
    while( dec && clip[k] > 0 && c.y( clip[k] - 1, k ) == c.y( clip[k], k ) )
    {
      for( int l = 0; dec && l < kNumCoeff; ++l )
        if( c.E( clip[k], clip[l], k, l ) != c.E( clip[k] - 1, clip[l], k, l ) ) dec = false;
      if( dec ) --clip[k];
    }
  }
}

// AlfCovariance::optimizeFilter( alfShape, clip, f, optimize_clip )
template<class C>
ALFG_HD float dOptimizeFilter( const C& c, int* clip, float* f, bool optimize_clip )
{
  const int size = kNumCoeff;
  int clip_max[kNumCoeff];
  float err_best, err_last;
  float kE[kNumCoeff][kNumCoeff];
  float ky[kNumCoeff];

  if( optimize_clip )
  {
    dGetClipMax( c, clip_max );
    for( int k = 0; k < size; ++k )
    {
      clip[k] = clip_max[k] > clip[k] ? clip_max[k] : clip[k];
      clip[k] = clip[k] < c.nb - 1 ? clip[k] : c.nb - 1;
    }
  }
  dSetEyFromClip( c, clip, kE, ky );
  dSolveByChol( kE, ky, f );
  err_best = dCalcErrorCoef( c, clip, f );

  int step = optimize_clip ? ( c.nb + 1 ) / 2 : 0;
  while( step > 0 )
  {
    float err_min = err_best;
    int idx_min = -1;
    int inc_min = 0;
    for( int k = 0; k < size - 1; ++k )
    {
      if( clip[k] - step >= clip_max[k] )
      {
        clip[k] -= step;
        ky[k] = c.y( clip[k], k );
        for( int l = 0; l < size; l++ )
        {
          kE[k][l] = c.E( clip[k], clip[l], k, l );
          kE[l][k] = c.E( clip[l], clip[k], l, k );
        }
        dSolveByChol( kE, ky, f );
        err_last = dCalcErrorCoef( c, clip, f );
        if( err_last < err_min ) { err_min = err_last; idx_min = k; inc_min = -step; }
        clip[k] += step;
      }
      if( clip[k] + step < c.nb )
      {
        clip[k] += step;
        ky[k] = c.y( clip[k], k );
        for( int l = 0; l < size; l++ )
        {
          kE[k][l] = c.E( clip[k], clip[l], k, l );
          kE[l][k] = c.E( clip[l], clip[k], l, k );
        }
        dSolveByChol( kE, ky, f );
        err_last = dCalcErrorCoef( c, clip, f );
        if( err_last < err_min ) { err_min = err_last; idx_min = k; inc_min = step; }
        clip[k] -= step;
      }
      ky[k] = c.y( clip[k], k );
      for( int l = 0; l < size; l++ )
      {
        kE[k][l] = c.E( clip[k], clip[l], k, l );
        kE[l][k] = c.E( clip[l], clip[k], l, k );
      }
    }
    if( idx_min >= 0 )
    {
      err_best = err_min;
      clip[idx_min] += inc_min;
      ky[idx_min] = c.y( clip[idx_min], idx_min );
      for( int l = 0; l < size; l++ )
      {
        kE[idx_min][l] = c.E( clip[idx_min], clip[l], idx_min, l );
        kE[l][idx_min] = c.E( clip[l], clip[idx_min], l, idx_min );
      }
    }
    else
    {
      --step;
    }
  }

  if( optimize_clip )
  {
    for( int k = 0; k < size - 1; ++k ) clip_max[k] = 0;
    float kE_max[kNumCoeff][kNumCoeff];
    float ky_max[kNumCoeff];
    dSetEyFromClip( c, clip_max, kE_max, ky_max );
    dSolveByChol( kE_max, ky_max, f );
    err_last = dCalcErrorCoef( c, clip_max, f );
    if( err_last < err_best )
    {
      err_best = err_last;
      for( int k = 0; k < size; ++k ) clip[k] = clip_max[k];
    }
    else
    {
      dReduceClipCost( c, clip );
      dSolveByChol( kE, ky, f );
    }
  }
  return err_best;
}

// ------------------------------------------------------------------ error of integer coefficients (calcErrorForCoeffs<>, 13 taps)
// linear: calcErrorForCoeffsLin_13 (scalar mirror of the SSE version, same order); uses E[0][0], y[0]
template<class C>
ALFG_HD float dErrLin13( const C& c, const int* coeff, const float invFactor )
{
  float vE1[4], vE5[4], vE9[4], vSum[4][4], verror[4], error;
  int i, n;
  for( i = 0; i < 4; i++ )
  {
    for( n = 0; n < 4; n++ ) vE1[n] = 0;
    for( n = i; n < 4; n++ ) vE1[n] = c.E( 0, 0, i, n + 1 ) * coeff[n + 1];
    for( n = 0; n < 4; n++ )
    {
      vE5[n] = c.E( 0, 0, i, n + 5 ) * coeff[n + 5];
      vE9[n] = c.E( 0, 0, i, n + 9 ) * coeff[n + 9];
      vSum[i][n] = vE1[n] + vE5[n] + vE9[n];
    }
  }
  for( n = 0; n < 4; n++ )
  {
    vSum[0][n] = vSum[n >> 1][( n & 1 ) << 1] + vSum[n >> 1][( ( n & 1 ) << 1 ) + 1];
    vSum[2][n] = vSum[( n >> 1 ) + 2][( n & 1 ) << 1] + vSum[( n >> 1 ) + 2][( ( n & 1 ) << 1 ) + 1];
  }
  for( n = 0; n < 4; n++ )
  {
    vSum[0][n] = vSum[( n >> 1 ) << 1][( n & 1 ) << 1] + vSum[( n >> 1 ) << 1][( ( n & 1 ) << 1 ) + 1];
    vE1[n] = ( ( ( c.E( 0, 0, n, n ) * coeff[n] ) + ( vSum[0][n] * 2 ) ) * invFactor ) - ( c.y( 0, n ) * 2 );
    verror[n] = vE1[n] * coeff[n];
  }
  for( i = 0; i < 4; i++ )
  {
    for( n = 0; n < 4; n++ ) vE5[n] = 0;
    for( n = i; n < 4; n++ ) vE5[n] = c.E( 0, 0, i + 4, n + 5 ) * coeff[n + 5];
    for( n = 0; n < 4; n++ )
    {
      vE9[n] = c.E( 0, 0, i + 4, n + 9 ) * coeff[n + 9];
      vSum[i][n] = vE5[n] + vE9[n];
    }
  }
  for( n = 0; n < 4; n++ )
  {
    vSum[0][n] = vSum[n >> 1][( n & 1 ) << 1] + vSum[n >> 1][( ( n & 1 ) << 1 ) + 1];
    vSum[2][n] = vSum[( n >> 1 ) + 2][( n & 1 ) << 1] + vSum[( n >> 1 ) + 2][( ( n & 1 ) << 1 ) + 1];
  }
  for( n = 0; n < 4; n++ )
  {
    vSum[0][n] = vSum[( n >> 1 ) << 1][( n & 1 ) << 1] + vSum[( n >> 1 ) << 1][( ( n & 1 ) << 1 ) + 1];
    vE1[n] = ( ( ( c.E( 0, 0, n + 4, n + 4 ) * coeff[n + 4] ) + ( vSum[0][n] * 2 ) ) * invFactor ) - ( c.y( 0, n + 4 ) * 2 );
    verror[n] = verror[n] + vE1[n] * coeff[n + 4];
  }
  for( i = 0; i < 4; i++ )
  {
    for( n = 0; n < 4; n++ ) vE9[n] = 0;
    for( n = i; n < 4; n++ ) vE9[n] = c.E( 0, 0, i + 8, n + 9 ) * coeff[n + 9];
    for( n = 0; n < 4; n++ ) vSum[i][n] = vE9[n];
  }
  for( n = 0; n < 4; n++ )
  {
    vSum[0][n] = vSum[n >> 1][( n & 1 ) << 1] + vSum[n >> 1][( ( n & 1 ) << 1 ) + 1];
    vSum[2][n] = vSum[( n >> 1 ) + 2][( n & 1 ) << 1] + vSum[( n >> 1 ) + 2][( ( n & 1 ) << 1 ) + 1];
  }
  for( n = 0; n < 4; n++ )
  {
    vSum[0][n] = vSum[( n >> 1 ) << 1][( n & 1 ) << 1] + vSum[( n >> 1 ) << 1][( ( n & 1 ) << 1 ) + 1];
    vE1[n] = ( ( ( c.E( 0, 0, n + 8, n + 8 ) * coeff[n + 8] ) + ( vSum[0][n] * 2 ) ) * invFactor ) - ( c.y( 0, n + 8 ) * 2 );
    verror[n] = verror[n] + vE1[n] * coeff[n + 8];
  }
  verror[0] = verror[0] + verror[1];
  verror[2] = verror[2] + verror[3];
  error = verror[0] + verror[2];
  error += ( ( c.E( 0, 0, 12, 12 ) * coeff[12] ) * invFactor - 2 * c.y( 0, 12 ) ) * coeff[12];
  return error * invFactor;
}

// non-linear: calcErrorForCoeffsNonLin<13>
template<class C>
ALFG_HD float dErrNonLin13( const C& c, const int* clip, const int* coeff, const float invFactor )
{
  float error = 0;
  for( int i = 0; i < kNumCoeff; i++ )
  {
    float sum = 0;
    for( int j = i + 1; j < kNumCoeff; j++ ) sum += c.E( clip[i], clip[j], i, j ) * coeff[j];
    error += ( ( c.E( clip[i], clip[i], i, i ) * coeff[i] + sum * 2 ) * invFactor - 2 * c.y( clip[i], i ) ) * coeff[i];
  }
  return error * invFactor;
}

template<class C>
ALFG_HD float dDiffErr( const C& c, bool doClip, const int* clip, const int* coeff, const int coeffBefore, const int coeffAfter, const int coeffPos, const float invFactor )
{
  float error = 0;
  const int coeffDiff = coeffAfter - coeffBefore;
  for( int i = 0; i < kNumCoeff; i++ )
  {
    const int ci = doClip ? clip[i] : 0;
    if( i == coeffPos )
    {
      float sum = 0;
      for( int j = i + 1; j < kNumCoeff; j++ ) sum += c.E( ci, doClip ? clip[j] : 0, i, j ) * coeff[j];
      error += ( invFactor * sum - c.y( ci, i ) ) * coeffDiff * 2;
      error += invFactor * ( c.E( ci, ci, i, i ) * ( coeffAfter * coeffAfter - coeffBefore * coeffBefore ) );
      break;
    }
    else
    {
      for( int j = i + 1; j < kNumCoeff; j++ )
        if( j == coeffPos ) error += 2 * invFactor * c.E( ci, doClip ? clip[j] : 0, i, j ) * coeffDiff * coeff[i];
    }
  }
  return error * invFactor;
}

// EncAdaptiveLoopFilter::deriveCoeffQuant( clip, coeffQuant, cov, shape(13), bitDepth, optimizeClip = false )
template<class C>
ALFG_HD double dDeriveCoeffQuant( const C& cov, int* filterClipp, int* filterCoeffQuant, const int bitDepth, const bool doClip )
{
  const int factor = 1 << ( bitDepth - 1 );
  const int max_value = factor - 1;
  const int min_value = -factor + 1;
  const float invFactor = float( 1.0 / ( ( double ) factor ) );
  float filterCoeff[kNumCoeff];

  dOptimizeFilter( cov, filterClipp, filterCoeff, false );
  for( int i = 0; i < kNumCoeff; i++ )   // roundFiltCoeff
  {
    const int sign = filterCoeff[i] > 0 ? 1 : -1;
    filterCoeffQuant[i] = int( filterCoeff[i] * sign * factor + 0.5 ) * sign;
  }
  for( int i = 0; i < kNumCoeff - 1; i++ )
  {
    int v = filterCoeffQuant[i] > min_value ? filterCoeffQuant[i] : min_value;
    filterCoeffQuant[i] = max_value < v ? max_value : v;
  }
  filterCoeffQuant[kNumCoeff - 1] = 0;

  int modified = 1;
  double errRef = doClip ? dErrNonLin13( cov, filterClipp, filterCoeffQuant, invFactor ) : dErrLin13( cov, filterCoeffQuant, invFactor );
  while( modified )
  {
    modified = 0;
    for( int sign = 1; sign >= -1; sign -= 2 )
    {
      double errMin = kDblMax;
      int minInd = -1;
      for( int k = 0; k < kNumCoeff - 1; k++ )
      {
        if( filterCoeffQuant[k] - sign > max_value || filterCoeffQuant[k] - sign < min_value ) continue;
        double error = errRef + dDiffErr( cov, doClip, filterClipp, filterCoeffQuant, filterCoeffQuant[k], filterCoeffQuant[k] - sign, k, invFactor );
        if( error < errMin ) { errMin = error; minInd = k; }
      }
      if( errMin < errRef )
      {
        filterCoeffQuant[minInd] -= sign;
        modified++;
        errRef = errMin;
      }
    }
  }
  return errRef;
}

// ------------------------------------------------------------------ merging (mergeClasses) building blocks
struct MergeJob
{
  int nb;          // covariance bins in use: nonLinearFlag ? 4 : 1
  int nonLinear;   // m_alfParamTemp.nonLinearFlag[CH_L]: clip optimisation while merging
  int doClip;      // m_useNonLinearAlfLuma || m_useNonLinearAlfChroma: calcErrorForCoeffs<true> variant
  int bitDepth;    // m_NUM_BITS
  const float* cov;   // kNumClasses * covStride( nb ) floats (m_alfCovarianceFrame[CH_L])
};

struct MergeResult
{
  int16_t filterIdx[kNumClasses][kNumClasses];             // m_filterIndices
  int16_t coeff    [kNumClasses][kNumClasses][kNumCoeff];  // [numFilters-1][filtIdx]: m_filterCoeffSet of deriveFilterCoeffs()
  int8_t  clip     [kNumClasses][kNumClasses][kNumCoeff];  // [numFilters-1][filtIdx]: m_filterClippSet
  float   errTab   [kNumClasses][kNumClasses][2];          // [numFilters-1][filtIdx]: errorTabForce0Coeff
};

ALFG_HD void pairOfIndex( int p, int& i, int& j )   // p-th pair (i < j) in the CPU loop order
{
  i = 0;
  int n = kNumClasses - 1;
  while( p >= n ) { p -= n; i++; n--; }
  j = i + 1 + p;
}

ALFG_HD void hypOfIndex( int t, int& numFilters, int& filtIdx )   // t-th (numFilters, filtIdx), filtIdx < numFilters
{
  numFilters = 1;
  while( t >= numFilters ) { t -= numFilters; numFilters++; }
  filtIdx = t;
}

// error of a merged pair (tmpCov.add + calculateError / optimizeFilterClip); clip in: merged clip, out: optimised clip
ALFG_HD float mergePairError( const float* covMerged, int nb, int i, int j, int nonLinear, int* clip )
{
  const int s = covStride( nb );
  CovPair c{ CovOne{ covMerged + i * s, nb }, CovOne{ covMerged + j * s, nb }, nb };
  if( nonLinear ) { float f[kNumCoeff]; return dOptimizeFilter( c, clip, f, true ); }
  return dCalculateError( c, clip );
}

ALFG_HD float mergeClassError( const float* covMerged, int nb, int i, int nonLinear, int* clip )
{
  CovOne c{ covMerged + i * covStride( nb ), nb };
  if( nonLinear ) { float f[kNumCoeff]; return dOptimizeFilter( c, clip, f, true ); }
  return dCalculateError( c, clip );
}

// one filter of deriveFilterCoeffs() for the hypothesis numFilters: sum of the classes of the group in class order
ALFG_HD void deriveOneFilter( const float* cov, int nb, const int16_t* filterIndices /*[25] of numFilters-1*/,
                              const int8_t* clipLevel /*[25][13] clipMerged[numFilters-1]*/, int filtIdx, int bitDepth, int doClip,
                              int16_t* outCoeff, int8_t* outClip, float* outErr )
{
  int clip[kNumCoeff];
  for( int k = 0; k < kNumCoeff; k++ ) clip[k] = 0;
  for( int c = 0; c < kNumClasses; c++ )   // clip of the first class of the group (deriveFilterCoeffs: found_clip)
    if( filterIndices[c] == filtIdx ) { for( int k = 0; k < kNumCoeff; k++ ) clip[k] = clipLevel[c * kNumCoeff + k]; break; }
  CovSel sel;
  sel.nb = nb;
  sel.pix = 0;
  for( int k = 0; k < kNumCoeff; k++ ) { sel.ky[k] = 0; for( int l = 0; l < kNumCoeff; l++ ) sel.kE[k][l] = 0; }
  const int s = covStride( nb );
  for( int c = 0; c < kNumClasses; c++ )
  {
    if( filterIndices[c] != filtIdx ) continue;
    CovOne one{ cov + c * s, nb };
    for( int k = 0; k < kNumCoeff; k++ )
    {
      sel.ky[k] += one.y( clip[k], k );
      for( int l = 0; l < kNumCoeff; l++ ) sel.kE[k][l] += one.E( clip[k], clip[l], k, l );
    }
    sel.pix += one.pixAcc();
  }
  int q[kNumCoeff];
  const double e = dDeriveCoeffQuant( sel, clip, q, bitDepth, doClip != 0 );
  outErr[1] = float( sel.pix + e );
  outErr[0] = sel.pix;
  for( int k = 0; k < kNumCoeff; k++ ) { outCoeff[k] = ( int16_t ) q[k]; outClip[k] = ( int8_t ) clip[k]; }
}

// filterIndices of the level numRemaining-1 from indexList (tail of the merging step)
ALFG_HD void mergeFilterIndices( const uint8_t* indexList, int16_t* filterIndicesLevel )
{
  uint8_t tmp[kNumClasses];
  for( int i = 0; i < kNumClasses; i++ ) tmp[i] = indexList[i];
  int ind = 0;
  for( int j = 0; j < kNumClasses; j++ )
  {
    bool exist = false;
    for( int i = 0; i < kNumClasses; i++ ) if( tmp[i] == j ) { exist = true; break; }
    if( exist )
    {
      for( int i = 0; i < kNumClasses; i++ ) if( tmp[i] == j ) { filterIndicesLevel[i] = ( int16_t ) ind; tmp[i] = ( uint8_t ) -1; }
      ind++;
    }
  }
}

// ------------------------------------------------------------------ merging kernel, as phases separated by block barriers
// One CUDA block (MG_THREADS threads) runs the whole greedy merging of mergeClasses():
//   per step: the candidate pairs are evaluated in parallel (only pairs that involve the class merged in the previous
//   step are re-evaluated: the others have the same inputs, hence the same float result), the best pair is found by a
//   tree reduction with the CPU tie-break (smallest cost, then first pair in loop order), and the merge itself
//   (covariance sum, clip copy, index lists) is applied. The host emulation runs the same phases thread by thread.
static constexpr int MG_THREADS = 256;

struct MergeSmem
{
  double  err[kNumClasses];
  uint8_t avail[kNumClasses];
  uint8_t indexList[kNumClasses];
  float   pairErr[kNumPairs];
  int8_t  pairClip[kNumPairs][kNumCoeff];
  double  redE[MG_THREADS];
  int     redP[MG_THREADS];
  int     b1, b2, last, nr;
  double  bestErr;
  int8_t  bestClip[kNumCoeff];
};

struct MergeBufs                 // device (or host-emulation) working memory of one call
{
  const float* cov;              // input: kNumClasses * covStride( nb )
  float*       covMerged;        // working copy of the covariances (merged in place)
  int8_t*      clipMerged;       // [kNumClasses levels][kNumClasses][kNumCoeff]
  MergeResult* res;
};

ALFG_HD void mgPhaseInit( MergeSmem& s, int tid, const MergeJob& j, const MergeBufs& b )
{
  const int n = kNumClasses * covStride( j.nb );
  for( int e = tid; e < n; e += MG_THREADS ) b.covMerged[e] = b.cov[e];
  for( int e = tid; e < kNumClasses * kNumClasses; e += MG_THREADS ) ( &b.res->filterIdx[0][0] )[e] = 0;
  if( tid == 0 ) { s.last = -1; s.nr = kNumClasses; s.bestErr = kDblMax; for( int k = 0; k < kNumCoeff; k++ ) s.bestClip[k] = 0; }
}

ALFG_HD void mgPhaseClasses( MergeSmem& s, int tid, const MergeJob& j, const MergeBufs& b )
{
  if( tid >= kNumClasses ) return;
  b.res->filterIdx[kNumClasses - 1][tid] = ( int16_t ) tid;
  s.indexList[tid] = ( uint8_t ) tid;
  s.avail[tid] = 1;
  int clip[kNumCoeff];
  for( int k = 0; k < kNumCoeff; k++ ) clip[k] = j.nonLinear ? kMergeMaxBins / 2 : 0;
  s.err[tid] = ( double ) mergeClassError( b.covMerged, j.nb, tid, j.nonLinear, clip );
  int8_t* cm = b.clipMerged + ( ( kNumClasses - 1 ) * kNumClasses + tid ) * kNumCoeff;
  for( int k = 0; k < kNumCoeff; k++ ) cm[k] = ( int8_t ) clip[k];
}

ALFG_HD void mgPhasePairs( MergeSmem& s, int tid, const MergeJob& j, const MergeBufs& b )
{
  const int nr = s.nr, last = s.last;
  for( int p = tid; p < kNumPairs; p += MG_THREADS )
  {
    int i, k;
    pairOfIndex( p, i, k );
    if( !s.avail[i] || !s.avail[k] ) continue;
    if( last >= 0 && i != last && k != last ) continue;   // unchanged inputs: cached result
    const int8_t* ci = b.clipMerged + ( ( nr - 1 ) * kNumClasses + i ) * kNumCoeff;
    const int8_t* ck = b.clipMerged + ( ( nr - 1 ) * kNumClasses + k ) * kNumCoeff;
    int clip[kNumCoeff];
    for( int l = 0; l < kNumCoeff; l++ ) clip[l] = ( ci[l] + ck[l] + 1 ) >> 1;
    s.pairErr[p] = mergePairError( b.covMerged, j.nb, i, k, j.nonLinear, clip );
    for( int l = 0; l < kNumCoeff; l++ ) s.pairClip[p][l] = ( int8_t ) clip[l];
  }
}

ALFG_HD bool mgBetter( double e, int p, double be, int bp )   // CPU order: strictly smaller cost, ties -> earlier pair
{
  if( p < 0 ) return false;
  if( bp < 0 ) return true;
  return e < be || ( e == be && p < bp );
}

ALFG_HD void mgPhaseLocalMin( MergeSmem& s, int tid )
{
  double be = kDblMax;
  int bp = -1;
  for( int p = tid; p < kNumPairs; p += MG_THREADS )
  {
    int i, k;
    pairOfIndex( p, i, k );
    if( !s.avail[i] || !s.avail[k] ) continue;
    const double e = ( double ) s.pairErr[p] - s.err[i] - s.err[k];
    if( e < be ) { be = e; bp = p; }                       // also rejects NaN and values >= DBL_MAX, as the CPU
  }
  s.redE[tid] = be;
  s.redP[tid] = bp;
}

ALFG_HD void mgPhaseReduce( MergeSmem& s, int tid, int stride )
{
  if( tid < stride && mgBetter( s.redE[tid + stride], s.redP[tid + stride], s.redE[tid], s.redP[tid] ) )
  {
    s.redE[tid] = s.redE[tid + stride];
    s.redP[tid] = s.redP[tid + stride];
  }
}

ALFG_HD void mgPhaseSelect( MergeSmem& s, int tid )
{
  if( tid ) return;
  const int bp = s.redP[0];
  s.b1 = 0; s.b2 = 1;
  if( bp >= 0 )
  {
    pairOfIndex( bp, s.b1, s.b2 );
    s.bestErr = ( double ) s.pairErr[bp];
    for( int l = 0; l < kNumCoeff; l++ ) s.bestClip[l] = s.pairClip[bp][l];
  }
}

ALFG_HD void mgPhaseApply( MergeSmem& s, int tid, const MergeJob& j, const MergeBufs& b )
{
  const int st = covStride( j.nb ), b1 = s.b1, b2 = s.b2, nr = s.nr;
  float* d = b.covMerged + b1 * st;
  const float* a = b.covMerged + b2 * st;
  for( int e = tid; e < st - 1; e += MG_THREADS ) d[e] = d[e] + a[e];          // operator+= (E, y, pixAcc)
  int8_t* dst = b.clipMerged + ( nr - 2 ) * kNumClasses * kNumCoeff;
  const int8_t* src = b.clipMerged + ( nr - 1 ) * kNumClasses * kNumCoeff;
  for( int e = tid; e < kNumClasses * kNumCoeff; e += MG_THREADS ) dst[e] = ( e / kNumCoeff == b1 ) ? s.bestClip[e % kNumCoeff] : src[e];
}

ALFG_HD void mgPhaseBook( MergeSmem& s, int tid, const MergeBufs& b )
{
  if( tid ) return;
  const int b1 = s.b1, b2 = s.b2;
  s.err[b1] = s.bestErr;
  s.avail[b2] = 0;
  for( int i = 0; i < kNumClasses; i++ ) if( s.indexList[i] == b2 ) s.indexList[i] = ( uint8_t ) b1;
  s.nr--;
  mergeFilterIndices( s.indexList, b.res->filterIdx[s.nr - 1] );
  s.last = b1;
}

// kernel 2: one thread per hypothesis (numFilters, filtIdx)
ALFG_HD void mgDeriveHyp( int t, const MergeJob& j, const MergeBufs& b )
{
  if( t >= kNumHyp ) return;
  int nf, f;
  hypOfIndex( t, nf, f );
  deriveOneFilter( b.cov, j.nb, b.res->filterIdx[nf - 1], b.clipMerged + ( nf - 1 ) * kNumClasses * kNumCoeff, f, j.bitDepth, j.doClip,
                   b.res->coeff[nf - 1][f], b.res->clip[nf - 1][f], b.res->errTab[nf - 1][f] );
}

// host emulation of the two kernels (same phases, threads run one after the other)
void hostMergeFilters( const MergeJob& job, const MergeBufs& bufs );

} // namespace alfgpu
