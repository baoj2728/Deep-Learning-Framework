#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <iostream>
#include <sstream>
#include <limits>
#include <cmath>

namespace needle {
namespace cuda {

#define BASE_THREAD_NUM 256

#define TILE 4
typedef float scalar_t;
const size_t ELEM_SIZE = sizeof(scalar_t);

struct CudaArray {
  CudaArray(const size_t size) {
    cudaError_t err = cudaMalloc(&ptr, size * ELEM_SIZE);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    this->size = size;
  }
  ~CudaArray() { cudaFree(ptr); }
  size_t ptr_as_int() { return (size_t)ptr; }

  scalar_t* ptr;
  size_t size;
};

struct CudaDims {
  dim3 block, grid;
};

CudaDims CudaOneDim(size_t size) {
  /**
   * Utility function to get cuda dimensions for 1D call
   */
  CudaDims dim;
  size_t num_blocks = (size + BASE_THREAD_NUM - 1) / BASE_THREAD_NUM;
  dim.block = dim3(BASE_THREAD_NUM, 1, 1);
  dim.grid = dim3(num_blocks, 1, 1);
  return dim;
}

#define MAX_VEC_SIZE 8
struct CudaVec {
  uint32_t size;
  int32_t data[MAX_VEC_SIZE];
};

CudaVec VecToCuda(const std::vector<int32_t>& x) {
  CudaVec shape;
  if (x.size() > MAX_VEC_SIZE) throw std::runtime_error("Exceeded CUDA supported max dimesions");
  shape.size = x.size();
  for (size_t i = 0; i < x.size(); i++) {
    shape.data[i] = x[i];
  }
  return shape;
}

////////////////////////////////////////////////////////////////////////////////
// Fill call
////////////////////////////////////////////////////////////////////////////////

__global__ void FillKernel(scalar_t* out, scalar_t val, size_t size) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = val;
}

void Fill(CudaArray* out, scalar_t val) {
  CudaDims dim = CudaOneDim(out->size);
  FillKernel<<<dim.grid, dim.block>>>(out->ptr, val, out->size);
}

////////////////////////////////////////////////////////////////////////////////
// Compact and setitem cals
////////////////////////////////////////////////////////////////////////////////

// Untility function to convert contiguous index i to memory location from strides


__global__ void CompactKernel(const scalar_t* a, scalar_t* out, size_t size, CudaVec shape,
                              CudaVec strides, size_t offset) {
  /**
   * The CUDA kernel for the compact opeation.  This should effectively map a single entry in the
   * non-compact input a, to the corresponding item (at location gid) in the compact array out.
   *
   * Args:
   *   a: CUDA pointer to a array
   *   out: CUDA point to out array
   *   size: size of out array
   *   shape: vector of shapes of a and out arrays (of type CudaVec, for past passing to CUDA kernel)
   *   strides: vector of strides of a array
   *   offset: offset of a array
   */
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;

  /// BEGIN SOLUTION
  if (gid >= size) return;

  size_t index = offset;
  size_t remaining = gid;
  for (int i = shape.size - 1; i >= 0; i--) {
    size_t coord = remaining % shape.data[i];
    remaining /= shape.data[i];
    index += coord * strides.data[i];
  }

  out[gid] = a[index];
  /// END SOLUTION
}

void Compact(const CudaArray& a, CudaArray* out, std::vector<int32_t> shape,
             std::vector<int32_t> strides, size_t offset) {
  /**
   * Compact an array in memory.  Unlike the C++ version, in CUDA this will primarily call the
   * relevant CUDA kernel. In this case, we illustrate how you should set this up (i.e., we give
   * you the code for this fuction, and also the prototype for the CompactKernel() function).  For
   * the functions after this, however, you'll need to define these kernels as you see fit to
   * execute the underlying function.
   *
   * Args:
   *   a: non-compact represntation of the array, given as input
   *   out: compact version of the array to be written
   *   shape: shapes of each dimension for a and out
   *   strides: strides of the *a* array (not out, which has compact strides)
   *   offset: offset of the *a* array (not out, which has zero offset, being compact)
   */

  // Nothing needs to be added here
  CudaDims dim = CudaOneDim(out->size);
  CompactKernel<<<dim.grid, dim.block>>>(a.ptr, out->ptr, out->size, VecToCuda(shape),
                                         VecToCuda(strides), offset);
}

__global__ void EwiseSetitemKernel(const scalar_t* a, scalar_t* out, size_t size, CudaVec shape,
                                   CudaVec strides, size_t offset) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;

  /// BEGIN SOLUTION
  if (gid >= size) return;

  size_t index = offset;
  size_t remaining = gid;
  for (int i = shape.size - 1; i >= 0; i--) {
    size_t coord = remaining % shape.data[i];
    remaining /= shape.data[i];
    index += coord * strides.data[i];
  }

  out[index] = a[gid];
  /// END SOLUTION
}

void EwiseSetitem(const CudaArray& a, CudaArray* out, std::vector<int32_t> shape,
                  std::vector<int32_t> strides, size_t offset) {
  /**
   * Set items in a (non-compact) array using CUDA.  Yyou will most likely want to implement a
   * EwiseSetitemKernel() function, similar to those above, that will do the actual work.
   *
   * Args:
   *   a: _compact_ array whose items will be written to out
   *   out: non-compact array whose items are to be written
   *   shape: shapes of each dimension for a and out
   *   strides: strides of the *out* array (not a, which has compact strides)
   *   offset: offset of the *out* array (not a, which has zero offset, being compact)
   */
  /// BEGIN SOLUTION
  CudaDims dim = CudaOneDim(a.size);
  EwiseSetitemKernel<<<dim.grid, dim.block>>>(a.ptr, out->ptr, a.size, VecToCuda(shape),
                                              VecToCuda(strides), offset);
  /// END SOLUTION
}

__global__ void ScalarSetitemKernel(size_t size, scalar_t val, scalar_t* out, CudaVec shape,
                                    CudaVec strides, size_t offset) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;

  /// BEGIN SOLUTION
  if (gid >= size) return;

  size_t index = offset;
  size_t remaining = gid;
  for (int i = shape.size - 1; i >= 0; i--) {
    size_t coord = remaining % shape.data[i];
    remaining /= shape.data[i];
    index += coord * strides.data[i];
  }

  out[index] = val;
  /// END SOLUTION
}

void ScalarSetitem(size_t size, scalar_t val, CudaArray* out, std::vector<int32_t> shape,
                   std::vector<int32_t> strides, size_t offset) {
  /**
   * Set items is a (non-compact) array
   *
   * Args:
   *   size: number of elements to write in out array (note that this will note be the same as
   *         out.size, because out is a non-compact subset array);  it _will_ be the same as the
   *         product of items in shape, but covenient to just pass it here.
   *   val: scalar value to write to
   *   out: non-compact array whose items are to be written
   *   shape: shapes of each dimension of out
   *   strides: strides of the out array
   *   offset: offset of the out array
   */
  /// BEGIN SOLUTION
  CudaDims dim = CudaOneDim(size);
  ScalarSetitemKernel<<<dim.grid, dim.block>>>(size, val, out->ptr, VecToCuda(shape),
                                               VecToCuda(strides), offset);
  /// END SOLUTION
}

////////////////////////////////////////////////////////////////////////////////
// Elementwise and scalar operations
////////////////////////////////////////////////////////////////////////////////


__global__ void EwiseAddKernel(const scalar_t* a, const scalar_t* b, scalar_t* out, size_t size) {
  // Calculate the global index of the thread.
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = a[gid] + b[gid];
}

void EwiseAdd(const CudaArray& a, const CudaArray& b, CudaArray* out) {
  /**
   * Add together two CUDA arrays.
   * Args:
   *   a: Input array 'a' to be added
   *   b: Input array 'b' to be added
   *   out: Output array to store the result of 'a + b'
   */
  CudaDims dim = CudaOneDim(out->size);

  // Kernel will execute on 'dim.grid' blocks, each containing 'dim.block' threads.
  EwiseAddKernel<<<dim.grid, dim.block>>>(a.ptr, b.ptr, out->ptr, out->size);
}

__global__ void ScalarAddKernel(const scalar_t* a, scalar_t val, scalar_t* out, size_t size) {
  // Calculate the global index of the thread.
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = a[gid] + val;
}

void ScalarAdd(const CudaArray& a, scalar_t val, CudaArray* out) {
  /**
   * Add a scalar value to every element of a CUDA array.
   * Args:
   *   a: Input array 'a'
   *   val: Scalar value to be added
   *   out: Output array to store the result of 'a + val'
   */
  CudaDims dim = CudaOneDim(out->size);

  // Launch the ScalarAddKernel that will add the scalar 'val' to each element of array 'a',
  // and store the result in array 'out'.
  ScalarAddKernel<<<dim.grid, dim.block>>>(a.ptr, val, out->ptr, out->size);
}

__global__ void EwiseMulKernel(const scalar_t* a, const scalar_t* b, scalar_t* out, size_t size) {
  // Calculate the global index of the thread.
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = a[gid] * b[gid];
}

void EwiseMul(const CudaArray& a, const CudaArray& b, CudaArray* out) {
  CudaDims dim = CudaOneDim(out->size);

  EwiseMulKernel<<<dim.grid, dim.block>>>(a.ptr, b.ptr, out->ptr, out->size);
}

__global__ void ScalarMulKernel(const scalar_t* a, scalar_t val, scalar_t* out, size_t size) {
  // Calculate the global index of the thread.
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = a[gid] * val;
}

void ScalarMul(const CudaArray& a, scalar_t val, CudaArray* out) {
  CudaDims dim = CudaOneDim(out->size);

  ScalarMulKernel<<<dim.grid, dim.block>>>(a.ptr, val, out->ptr, out->size);
}


__global__ void EwiseDivKernel(const scalar_t* a, const scalar_t* b, scalar_t* out, size_t size) {
  // Calculate the global index of the thread.
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = a[gid] / b[gid];
}

void EwiseDiv(const CudaArray& a, const CudaArray& b, CudaArray* out) {
  CudaDims dim = CudaOneDim(out->size);

  EwiseDivKernel<<<dim.grid, dim.block>>>(a.ptr, b.ptr, out->ptr, out->size);
}

__global__ void ScalarDivKernel(const scalar_t* a, scalar_t val, scalar_t* out, size_t size) {
  // Calculate the global index of the thread.
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = a[gid] / val;
}

void ScalarDiv(const CudaArray& a, scalar_t val, CudaArray* out) {
  CudaDims dim = CudaOneDim(out->size);

  ScalarDivKernel<<<dim.grid, dim.block>>>(a.ptr, val, out->ptr, out->size);
}


__global__ void ScalarPowerKernel(const scalar_t* a, scalar_t val, scalar_t* out, size_t size) {
  // Calculate the global index of the thread.
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = std::pow(a[gid], val);
}

void ScalarPower(const CudaArray& a, scalar_t val, CudaArray* out) {
  CudaDims dim = CudaOneDim(out->size);

  ScalarPowerKernel<<<dim.grid, dim.block>>>(a.ptr, val, out->ptr, out->size);
}


__global__ void EwiseMaximumKernel(const scalar_t* a, const scalar_t* b, scalar_t* out, size_t size) {
  // Calculate the global index of the thread.
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = max(a[gid], b[gid]);
}

void EwiseMaximum(const CudaArray& a, const CudaArray& b, CudaArray* out) {
  CudaDims dim = CudaOneDim(out->size);

  EwiseMaximumKernel<<<dim.grid, dim.block>>>(a.ptr, b.ptr, out->ptr, out->size);
}

__global__ void ScalarMaximumKernel(const scalar_t* a, scalar_t val, scalar_t* out, size_t size) {
  // Calculate the global index of the thread.
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = max(a[gid], val);
}

void ScalarMaximum(const CudaArray& a, scalar_t val, CudaArray* out) {
  CudaDims dim = CudaOneDim(out->size);

  ScalarMaximumKernel<<<dim.grid, dim.block>>>(a.ptr, val, out->ptr, out->size);
}


__global__ void EwiseEqKernel(const scalar_t* a, const scalar_t* b, scalar_t* out, size_t size) {
  // Calculate the global index of the thread.
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = a[gid] == b[gid] ? 1.0f : 0.0f;
}

void EwiseEq(const CudaArray& a, const CudaArray& b, CudaArray* out) {
  CudaDims dim = CudaOneDim(out->size);

  EwiseEqKernel<<<dim.grid, dim.block>>>(a.ptr, b.ptr, out->ptr, out->size);
}

__global__ void ScalarEqKernel(const scalar_t* a, scalar_t val, scalar_t* out, size_t size) {
  // Calculate the global index of the thread.
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = a[gid] == val ? 1.0f : 0.0f;
}

void ScalarEq(const CudaArray& a, scalar_t val, CudaArray* out) {
  CudaDims dim = CudaOneDim(out->size);

  ScalarEqKernel<<<dim.grid, dim.block>>>(a.ptr, val, out->ptr, out->size);
}


__global__ void EwiseGeKernel(const scalar_t* a, const scalar_t* b, scalar_t* out, size_t size) {
  // Calculate the global index of the thread.
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = a[gid] >= b[gid] ? 1.0f : 0.0f;
}

void EwiseGe(const CudaArray& a, const CudaArray& b, CudaArray* out) {
  CudaDims dim = CudaOneDim(out->size);

  EwiseGeKernel<<<dim.grid, dim.block>>>(a.ptr, b.ptr, out->ptr, out->size);
}

__global__ void ScalarGeKernel(const scalar_t* a, scalar_t val, scalar_t* out, size_t size) {
  // Calculate the global index of the thread.
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = a[gid] >= val ? 1.0f : 0.0f;
}

void ScalarGe(const CudaArray& a, scalar_t val, CudaArray* out) {
  CudaDims dim = CudaOneDim(out->size);

  ScalarGeKernel<<<dim.grid, dim.block>>>(a.ptr, val, out->ptr, out->size);
}


__global__ void EwiseLogKernel(const scalar_t* a, scalar_t* out, size_t size) {
  // Calculate the global index of the thread.
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = std::log(a[gid]);
}

void EwiseLog(const CudaArray& a, CudaArray* out) {
  CudaDims dim = CudaOneDim(out->size);

  EwiseLogKernel<<<dim.grid, dim.block>>>(a.ptr, out->ptr, out->size);
}


__global__ void EwiseExpKernel(const scalar_t* a, scalar_t* out, size_t size) {
  // Calculate the global index of the thread.
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = std::exp(a[gid]);
}

void EwiseExp(const CudaArray& a, CudaArray* out) {
  CudaDims dim = CudaOneDim(out->size);

  EwiseExpKernel<<<dim.grid, dim.block>>>(a.ptr, out->ptr, out->size);
}


__global__ void EwiseTanhKernel(const scalar_t* a, scalar_t* out, size_t size) {
  // Calculate the global index of the thread.
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = std::tanh(a[gid]);
}

void EwiseTanh(const CudaArray& a, CudaArray* out) {
  CudaDims dim = CudaOneDim(out->size);

  EwiseTanhKernel<<<dim.grid, dim.block>>>(a.ptr, out->ptr, out->size);
}


/**
 * In the code the follows, use the above template to create analogous elementise
 * and and scalar operators for the following functions.  See the numpy backend for
 * examples of how they should work.
 *   - EwiseMul, ScalarMul
 *   - EwiseDiv, ScalarDiv
 *   - ScalarPower
 *   - EwiseMaximum, ScalarMaximum
 *   - EwiseEq, ScalarEq
 *   - EwiseGe, ScalarGe
 *   - EwiseLog
 *   - EwiseExp
 *   - EwiseTanh
 *
 * If you implement all these naively, there will be a lot of repeated code, so
 * you are welcome (but not required), to use macros or templates to define these
 * functions (however you want to do so, as long as the functions match the proper)
 * signatures above.
 */


////////////////////////////////////////////////////////////////////////////////
// Elementwise and scalar operations
////////////////////////////////////////////////////////////////////////////////
constexpr size_t L = TILE;
constexpr size_t S = 16;
constexpr size_t V = 1;

__global__ void MatmulKernal(const scalar_t* a, const scalar_t* b, scalar_t* out,
                             uint32_t M, uint32_t N, uint32_t P) {
  __shared__ scalar_t sA[L][S];
  __shared__ scalar_t sB[S][L];
  float c[V][V] = {};
  float ar[V], br[V];

  size_t tx = threadIdx.x;
  size_t ty = threadIdx.y;

  size_t blockRow = blockIdx.y * L;
  size_t blockCol = blockIdx.x * L;

  for (size_t k = 0; k < N; k += S) {
    for (size_t idx = ty * blockDim.x + tx; idx < L * S; idx += blockDim.x * blockDim.y) {
      size_t row = idx / S;
      size_t col = idx % S;

      if (blockRow + row < M && k + col < N) sA[row][col] = a[(blockRow + row) * N + k + col];
      else sA[row][col] = 0;
    }

    for (size_t idx = ty * blockDim.x + tx; idx < L * S; idx += blockDim.x * blockDim.y) {
      size_t row = idx / L;
      size_t col = idx % L;

      if (k + row < N && blockCol + col < P) sB[row][col] = b[(k + row) * P + blockCol + col];
      else sB[row][col] = 0;

    }

    __syncthreads();

    for (size_t idx = 0; idx < S; idx++) {
      for (int i = 0; i < V; i++) {
        ar[i] = sA[threadIdx.y * V + i][idx];
      }
      for (int i = 0; i < V; i++) {
        br[i] = sB[idx][threadIdx.x * V + i];
      }

      for (int y = 0; y < V; y++) {
        for (int x = 0; x < V; x++) {
          c[y][x] += ar[y] * br[x];
        }
      }
    }
    __syncthreads();
  }

  size_t colBase = blockIdx.x * L + threadIdx.x * V;
  size_t rowBase = blockIdx.y * L + threadIdx.y * V;

  for (int y = 0; y < V; y++) {
    for (int x = 0; x < V; x++) {
      size_t row = rowBase + y;
      size_t col = colBase + x;

      if (row < M && col < P) {
        out[row * P + col] = c[y][x];
      }
    }
  }
}

void Matmul(const CudaArray& a, const CudaArray& b, CudaArray* out, uint32_t M, uint32_t N,
            uint32_t P) {
  /**
   * Multiply two (compact) matrices into an output (also comapct) matrix.  You will want to look
   * at the lecture and notes on GPU-based linear algebra to see how to do this.  Since ultimately
   * mugrade is just evaluating correctness, you _can_ implement a version that simply parallelizes
   * over (i,j) entries in the output array.  However, to really get the full benefit of this
   * problem, we would encourage you to use cooperative fetching, shared memory register tiling,
   * and other ideas covered in the class notes.  Note that unlike the tiled matmul function in
   * the CPU backend, here you should implement a single function that works across all size
   * matrices, whether or not they are a multiple of a tile size.  As with previous CUDA
   * implementations, this function here will largely just set up the kernel call, and you should
   * implement the logic in a separate MatmulKernel() call.
   *
   *
   * Args:
   *   a: compact 2D array of size m x n
   *   b: comapct 2D array of size n x p
   *   out: compact 2D array of size m x p to write the output to
   *   M: rows of a / out
   *   N: columns of a / rows of b
   *   P: columns of b / out
   */

  /// BEGIN SOLUTION
  dim3 threadsPerBlock(L / V, L / V);
  dim3 numBlocks((P + L - 1) / L,
                 (M + L - 1) / L);

  MatmulKernal<<<numBlocks, threadsPerBlock>>>(a.ptr, b.ptr, out->ptr, M, N, P);

  /// END SOLUTION
}

////////////////////////////////////////////////////////////////////////////////
// Max and sum reductions
////////////////////////////////////////////////////////////////////////////////
__global__ void ReduceMaxKernal(const scalar_t* a, scalar_t* out, size_t size, size_t reduce_size) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) {
    size_t start = gid * reduce_size;
    size_t end = start + reduce_size;

    scalar_t result = a[start];
    for (size_t i = start; i < end; i++) {
      result = max(result, a[i]);
    }
    out[gid] = result;
  }
}

void ReduceMax(const CudaArray& a, CudaArray* out, size_t reduce_size) {
  /**
   * Reduce by taking maximum over `reduce_size` contiguous blocks.  Even though it is inefficient,
   * for simplicity you can perform each reduction in a single CUDA thread.
   *
   * Args:
   *   a: compact array of size a.size = out.size * reduce_size to reduce over
   *   out: compact array to write into
   *   redice_size: size of the dimension to reduce over
   */
  /// BEGIN SOLUTION
  CudaDims dim = CudaOneDim(out->size);

  ReduceMaxKernal<<<dim.grid, dim.block>>>(a.ptr, out->ptr, out->size, reduce_size);
  /// END SOLUTION
}


__global__ void ReduceSumKernal(const scalar_t* a, scalar_t* out, size_t size, size_t reduce_size) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) {
    size_t start = gid * reduce_size;
    size_t end = start + reduce_size;

    scalar_t result = 0.0f;
    for (size_t i = start; i < end; i++) {
      result += a[i];
    }
    out[gid] = result;
  }
}

void ReduceSum(const CudaArray& a, CudaArray* out, size_t reduce_size) {
  /**
   * Reduce by taking summation over `reduce_size` contiguous blocks.  Again, for simplicity you
   * can perform each reduction in a single CUDA thread.
   *
   * Args:
   *   a: compact array of size a.size = out.size * reduce_size to reduce over
   *   out: compact array to write into
   *   redice_size: size of the dimension to reduce over
   */
  /// BEGIN SOLUTION
  CudaDims dim = CudaOneDim(out->size);

  ReduceSumKernal<<<dim.grid, dim.block>>>(a.ptr, out->ptr, out->size, reduce_size);
  /// END SOLUTION
}


// Only selected power-of-two head dimensions are supported: 16, 32, 64,
// 128, and 256. For these kernels D_PAD == D, so there is no feature padding.
// We retain a single tuned configuration per D except at D=64, where the
// existing sequence-length-dependent dispatch and tuning choices are preserved.
constexpr int WARP_SIZE = 32;

constexpr int DELTA_THREADS = 128;
constexpr int DELTA_WARPS = DELTA_THREADS / WARP_SIZE;



/**
 * Computes the per-row dot product delta[b, h, i] = sum_d (O[b, h, i, d] * dO[b, h, i, d])
 * required by the FlashAttention backward pass. Each warp reduces one query row using
 * warp-shuffle reductions.
 *
 * Args:
 *   dO: Upstream output gradient tensor of shape (B, H, N, D).
 *   O: Forward attention output tensor of shape (B, H, N, D).
 *   Dout: Output delta buffer of shape (B, H, N).
 *   B: Batch size.
 *   H: Number of attention heads.
 *   N: Sequence length.
 *   D: Head dimension.
 */
__global__ void InitDeltaMatrixKernel(const scalar_t* dO, const scalar_t* O, scalar_t* Dout,
                                      size_t B, size_t H, size_t N, size_t D) {
  const size_t batch_head = blockIdx.y;
  const size_t warp_id = threadIdx.x / WARP_SIZE;
  const int lane_id = threadIdx.x % WARP_SIZE;

  const size_t row = blockIdx.x * DELTA_WARPS + warp_id;

  if (row >= N) return;

  const size_t base = (batch_head * N + row) * D;
  float sum = 0.0f;

  for (size_t d = lane_id; d < D; d += WARP_SIZE) {
    sum += (float)O[base + d] * (float)dO[base + d];
  }

  for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
    sum += __shfl_down_sync(0xffffffffu, sum, offset);
  }

  if (lane_id == 0) {
    Dout[batch_head * N + row] = (scalar_t)sum;
  }
}



/**
 * Tiled FP32 FlashAttention forward CUDA kernel. Each thread block owns an FBR-row
 * query tile in shared memory and streams K/V tiles of size FBC, computing QK^T,
 * online softmax (via warp shuffles), and P@V in registers without materializing S or P
 * in global memory.
 *
 * Template Args:
 *   FBR: Query tile row size.
 *   FBC: Key/value tile column size.
 *   FTHREADS: Number of threads per block.
 *   D_PAD: Padded head dimension (equal to D for supported powers of two).
 *   PV_VEC4: Enables vectorized float4 loads/stores for P@V accumulation and output writeback.
 *   LANES_PER_ROW: Number of warp lanes cooperating on each query row.
 *
 * Args:
 *   q, k, v: Input query, key, and value tensors of shape (B, H, N, D).
 *   out: Output attention tensor of shape (B, H, N, D).
 *   lse: Output log-sum-exp tensor of shape (B, H, N) for backward recomputation.
 *   B, H, N, D: Tensor dimensions (batch, heads, sequence length, head dim).
 *   causal: If true, applies causal upper-triangular masking and skips fully masked tiles.
 */
template <int FBR, int FBC, int FTHREADS, int D_PAD, bool PV_VEC4 = false,
          int LANES_PER_ROW = 16>
__global__ void FlashAttentionForwardKernel_MatMul(
    const scalar_t* q, const scalar_t* k, const scalar_t* v,
    scalar_t* out, scalar_t* lse,
    size_t B, size_t H, size_t N, size_t D, bool causal) {

  constexpr int FNUM_WARPS = FTHREADS / WARP_SIZE;
  static_assert(FTHREADS % WARP_SIZE == 0);
  static_assert(FBR % FNUM_WARPS == 0);
  static_assert(FBR >= FNUM_WARPS * 4);
  static_assert(FBC % 8 == 0);
  // Number of queries assigned to each warp
  constexpr int ROWS_PER_WARP = FBR / FNUM_WARPS;

  // Divide each warp into sections for threads to process
  static_assert(WARP_SIZE % LANES_PER_ROW == 0);
  static_assert(FBC % LANES_PER_ROW == 0);
  constexpr int LANES_PER_COL = WARP_SIZE / LANES_PER_ROW;
  constexpr int ROWS_PER_THREAD = (ROWS_PER_WARP + LANES_PER_COL - 1) / LANES_PER_COL;
  constexpr int COLS_PER_THREAD = (FBC + LANES_PER_ROW - 1) / LANES_PER_ROW;
  
  // Number of output feature columns assigned to each thread
  constexpr int FEATURES_PER_THREAD =
      (D_PAD + LANES_PER_ROW - 1) / LANES_PER_ROW;

  // Vectorized float4 P@V: 4 adjacent features per lane per 64-feature tile.
  // Valid for any D_PAD divisible by LANES_PER_ROW * 4 (64, 128, 256).
  static_assert(!PV_VEC4 || (D_PAD % (LANES_PER_ROW * 4) == 0),
                "PV_VEC4 requires D_PAD divisible by LANES_PER_ROW * 4");
  static_assert(D_PAD % 4 == 0, "D_PAD must be divisible by 4 for float4 loads");

  // Identify the query tile, batch/head, warp, and lane
  const size_t tileIdx = blockIdx.x;
  const size_t BatchHeadIdx = blockIdx.y;
  const size_t tid = threadIdx.x;
  const int warp_id = tid / WARP_SIZE;
  const int lane_id = tid % WARP_SIZE;

  // Offset of the current batch/head in Q/K/V
  const size_t base = BatchHeadIdx * N * D;
  /// Number of K/V tiles
  const size_t Tc = (N + FBC - 1) / FBC;
  // First query for this tile
  const size_t q_start = tileIdx * FBR;

  // Map lanes to row and column positions
  const int row_group = lane_id / LANES_PER_ROW;
  const int col_group = lane_id % LANES_PER_ROW;

  // Starting row and column of this thread's section in S = QK^T
  const int row_base = row_group * ROWS_PER_THREAD;
  const int col_base = col_group * COLS_PER_THREAD;

  // Dynamic shared-memory tiles for Q, K (row-major), and V.
  // Supports up to 64 KiB on Turing (e.g. D=256 32x16, D=128 64x32).
  constexpr bool USE_K_SWIZZLE = (D_PAD == 256) || ((D_PAD == 128 || D_PAD == 64) && FBR >= 32 && FBC >= 32);
  constexpr int K_STRIDE = D_PAD + (USE_K_SWIZZLE ? 0 : 4);
  extern __shared__ __align__(16) scalar_t smem_buf[];
  scalar_t (*Q_shared)[D_PAD] = reinterpret_cast<scalar_t (*)[D_PAD]>(smem_buf);
  scalar_t (*K_shared)[K_STRIDE] = reinterpret_cast<scalar_t (*)[K_STRIDE]>(smem_buf + FBR * D_PAD);
  scalar_t (*V_shared)[D_PAD] = reinterpret_cast<scalar_t (*)[D_PAD]>(smem_buf + FBR * D_PAD + FBC * K_STRIDE);

  // Per-thread running softmax maximum and denominator
  float m[ROWS_PER_THREAD];
  float l[ROWS_PER_THREAD];

  // Per-thread output accumulator for O = PV
  float acc[ROWS_PER_THREAD][FEATURES_PER_THREAD];
  
  // Per-thread attention probabilities for the current K/V tile
  float p_reg[ROWS_PER_THREAD][COLS_PER_THREAD];

  // Scale attention scores by 1/sqrt(D)
  const float scale = rsqrtf((float)D);

  // Load Q into shared memory using 128-bit float4 loads
  constexpr int D_VEC4 = D_PAD / 4;
  for (size_t idx = tid; idx < (size_t)FBR * D_VEC4; idx += FTHREADS) {
    const int r = idx / D_VEC4;
    const int d4 = (idx % D_VEC4) * 4;
    const size_t query_row = q_start + r;

    float4 qv;
    if (query_row < N) {
      qv = *reinterpret_cast<const float4*>(q + base + query_row * D + d4);
      qv.x *= scale;
      qv.y *= scale;
      qv.z *= scale;
      qv.w *= scale;
    } else {
      qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    *reinterpret_cast<float4*>(&Q_shared[r][d4]) = qv;
  }
  __syncthreads();

  // Initialize online softmax state and output accumulator
  for (int i = 0; i < ROWS_PER_THREAD; i++) {
    m[i] = -INFINITY;
    l[i] = 0.0f;

    for (int f = 0; f < FEATURES_PER_THREAD; f++) {
      acc[i][f] = 0.0f;
    }
  }

  // Number of float4 vectors in one K/V tile
  constexpr int VEC4_PER_TILE = FBC * D_VEC4;
  constexpr int LOAD_ITERATIONS = (VEC4_PER_TILE + FTHREADS - 1) / FTHREADS;

  // Number of K/V tiles to attend to under causal attention
  const size_t causal_tile_limit = (q_start + FBR + FBC - 1) / FBC;
  size_t tiles_to_process;
  if (causal && causal_tile_limit < Tc) {
      tiles_to_process = causal_tile_limit;
  } else {
      tiles_to_process = Tc;
  }

  // Mask including all 32 lanes for warp shuffle
  constexpr unsigned FULL_MASK = 0xffffffffu;

  // Load K (row-major) and V tiles into shared memory using float4
  for (size_t Ti = 0; Ti < tiles_to_process; Ti++) {
    #pragma unroll
    for (size_t i = 0; i < LOAD_ITERATIONS; i++) {
      const size_t idx = tid + FTHREADS * i;

      if (idx < VEC4_PER_TILE) {
        const int row = idx / D_VEC4;
        const int d4 = (idx % D_VEC4) * 4;
        const size_t key_row = Ti * FBC + row;

        float4 kv, vv;
        if (key_row < N) {
          kv = *reinterpret_cast<const float4*>(k + base + key_row * D + d4);
          vv = *reinterpret_cast<const float4*>(v + base + key_row * D + d4);
        } else {
          kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if (USE_K_SWIZZLE) {
          const int k_col4 = (d4 >> 2) ^ (row & 7);
          *reinterpret_cast<float4*>(&K_shared[row][k_col4 << 2]) = kv;
        } else {
          *reinterpret_cast<float4*>(&K_shared[row][d4]) = kv;
        }
        *reinterpret_cast<float4*>(&V_shared[row][d4]) = vv;
      }
    }
    __syncthreads();

    // Compute this thread's section of S = Q @ K^T using float4 SMEM loads
    float scores[ROWS_PER_THREAD][COLS_PER_THREAD] = {};

    for (int d = 0; d < D_PAD; d += 4) {
      float4 qr[ROWS_PER_THREAD];
      float4 kr[COLS_PER_THREAD];

      #pragma unroll
      for (int i = 0; i < ROWS_PER_THREAD; i++) {
        const int q_local = warp_id * ROWS_PER_WARP + row_base + i;
        qr[i] = *reinterpret_cast<const float4*>(&Q_shared[q_local][d]);
      }

      const int d_col4 = d >> 2;
      #pragma unroll
      for (int j = 0; j < COLS_PER_THREAD; j++) {
        const int c = col_base + j;
        if (USE_K_SWIZZLE) {
          const int k_col4 = d_col4 ^ (c & 7);
          kr[j] = *reinterpret_cast<const float4*>(&K_shared[c][k_col4 << 2]);
        } else {
          kr[j] = *reinterpret_cast<const float4*>(&K_shared[c][d]);
        }
      }

      #pragma unroll
      for (int i = 0; i < ROWS_PER_THREAD; i++) {
        #pragma unroll
        for (int j = 0; j < COLS_PER_THREAD; j++) {
          float acc_s = scores[i][j];
          acc_s = fmaf(qr[i].x, kr[j].x, acc_s);
          acc_s = fmaf(qr[i].y, kr[j].y, acc_s);
          acc_s = fmaf(qr[i].z, kr[j].z, acc_s);
          acc_s = fmaf(qr[i].w, kr[j].w, acc_s);
          scores[i][j] = acc_s;
        }
      }
    }

    // Apply boundary and causal masks (skip causal check on full interior tiles)
    const size_t tile_k_start = Ti * FBC;
    const bool need_causal_mask = causal && (tile_k_start + FBC - 1 > q_start);
    const bool need_bound_mask = (q_start + FBR > N) || (tile_k_start + FBC > N);

    if (need_causal_mask || need_bound_mask) {
      #pragma unroll
      for (int i = 0; i < ROWS_PER_THREAD; i++) {
        const int q_local = warp_id * ROWS_PER_WARP + row_base + i;
        const size_t query_row = q_start + q_local;

        #pragma unroll
        for (int j = 0; j < COLS_PER_THREAD; j++) {
          const int c = col_base + j;
          const size_t key_row = tile_k_start + c;

          bool valid = (query_row < N) && (key_row < N);
          if (need_causal_mask) {
            valid = valid && (key_row <= query_row);
          }

          if (!valid) {
            scores[i][j] = -INFINITY;
          }
        }
      }
    }

    // Blockwise online softmax
    for (int i = 0; i < ROWS_PER_THREAD; i++) {
      // Maximum score for this query
      float local_max = -INFINITY;
      for (int j = 0; j < COLS_PER_THREAD; j++) {
        local_max = fmaxf(local_max, scores[i][j]);
      }

      // Maximum across the eight lanes owning this query
      for (int offset = LANES_PER_ROW / 2; offset > 0; offset /= 2) {
        const float other = __shfl_xor_sync(FULL_MASK, local_max, offset);
        local_max = fmaxf(local_max, other);
      }

      // Update the running maximum
      const float old_max = m[i];
      const float new_max = fmaxf(old_max, local_max);
      float alpha;
      if (old_max == -INFINITY) {
        alpha = 0.0f;
      } else {
        alpha = __expf(old_max - new_max);
      }

      // Sum unnormalized attention weights
      float local_sum = 0.0f;
      for (int j = 0; j < COLS_PER_THREAD; j++) {
        float p;
        if (scores[i][j] == -INFINITY) {
          p = 0.0f;
        } else {
          p = __expf(scores[i][j] - new_max);
        }
        p_reg[i][j] = p;
        local_sum += p;
      }

      // Sum attention weights across the query's lanes
      for (int offset = LANES_PER_ROW / 2; offset > 0; offset /= 2) {
        local_sum += __shfl_xor_sync(FULL_MASK, local_sum, offset);
      }

      // Update online softmax state based on the new maximum
      l[i] = alpha * l[i] + local_sum;
      m[i] = new_max;
      for (int f = 0; f < FEATURES_PER_THREAD; f++) {
        acc[i][f] *= alpha;
      }
    }

    if (PV_VEC4) {
      // Specialize P@V for D=256.  The first 16 lanes of each half-warp
      // correspond to 16 output-column groups.  Each lane now owns four
      // CONSECUTIVE features in each 64-feature tile, rather than 16
      // features interleaved at stride 16. This enables float4 V loads.
      //
      // Layout per lane: feature = tile*64 + col_group*4 + component.
      // Across 16 lanes, each tile covers 64 contiguous output features.
      // The P probability is still shuffled only ONCE per key column
      // (not once per feature), as in the original kernel.
      #pragma unroll 1
      for (int owner_lane = 0; owner_lane < LANES_PER_ROW; ++owner_lane) {
        const int source_lane = row_group * LANES_PER_ROW + owner_lane;
        #pragma unroll
        for (int j = 0; j < COLS_PER_THREAD; ++j) {
          const int c = owner_lane * COLS_PER_THREAD + j;
          float p_vals[ROWS_PER_THREAD];
          #pragma unroll
          for (int i = 0; i < ROWS_PER_THREAD; ++i) {
            p_vals[i] = __shfl_sync(FULL_MASK, p_reg[i][j], source_lane);
          }
          // Four features are fetched with ONE vector shared load.
          #pragma unroll
          for (int ft = 0; ft < FEATURES_PER_THREAD / 4; ++ft) {
            const int feature4 = ft * (LANES_PER_ROW * 4) + col_group * 4;
            const float4 v4 = *reinterpret_cast<const float4*>(
                &V_shared[c][feature4]);
            #pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; ++i) {
              acc[i][ft * 4 + 0] = fmaf(p_vals[i], v4.x, acc[i][ft * 4 + 0]);
              acc[i][ft * 4 + 1] = fmaf(p_vals[i], v4.y, acc[i][ft * 4 + 1]);
              acc[i][ft * 4 + 2] = fmaf(p_vals[i], v4.z, acc[i][ft * 4 + 2]);
              acc[i][ft * 4 + 3] = fmaf(p_vals[i], v4.w, acc[i][ft * 4 + 3]);
            }
          }
        }
      }
    } else {
      // Original striped scalar P@V path for baseline and other D values.
      for (int owner_lane = 0; owner_lane < LANES_PER_ROW; owner_lane++) {
        const int source_lane = row_group * LANES_PER_ROW + owner_lane;
        for (int j = 0; j < COLS_PER_THREAD; j++) {
          const int c = owner_lane * COLS_PER_THREAD + j;
          float p_vals[ROWS_PER_THREAD];
          for (int i = 0; i < ROWS_PER_THREAD; i++) {
            p_vals[i] = __shfl_sync(FULL_MASK, p_reg[i][j], source_lane);
          }
          for (int f = 0; f < FEATURES_PER_THREAD; f++) {
            const int feature = col_group + f * LANES_PER_ROW;
            if (feature >= D) continue;
            const float v_val = (float)V_shared[c][feature];
            for (int i = 0; i < ROWS_PER_THREAD; i++) {
              acc[i][f] = fmaf(p_vals[i], v_val, acc[i][f]);
            }
          }
        }
      }
    }
    __syncthreads();
  }

  // Write final attention outputs and log-sum-exp
  for (int i = 0; i < ROWS_PER_THREAD; i++) {
    const int q_local = warp_id * ROWS_PER_WARP + row_base + i;
    const size_t query_row = q_start + q_local;

    if (q_local >= FBR || query_row >= N) {
      continue;
    }

    if (PV_VEC4) {
      // The output row and every feature4 start are 16-byte aligned
      // for D=256, so one vector store writes four adjacent features.
      #pragma unroll
      for (int ft = 0; ft < FEATURES_PER_THREAD / 4; ++ft) {
        const int feature4 = ft * (LANES_PER_ROW * 4) + col_group * 4;
        float4 result;
        if (l[i] > 0.0f) {
          result = make_float4(
              acc[i][ft * 4 + 0] / l[i],
              acc[i][ft * 4 + 1] / l[i],
              acc[i][ft * 4 + 2] / l[i],
              acc[i][ft * 4 + 3] / l[i]);
        } else {
          result = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        *reinterpret_cast<float4*>(out + base + query_row * D + feature4) =
            result;
      }
    } else {
      for (int f = 0; f < FEATURES_PER_THREAD; ++f) {
        const int feature = col_group + f * LANES_PER_ROW;
        if (feature < D) {
          out[base + query_row * D + feature] =
              (l[i] > 0.0f) ? (scalar_t)(acc[i][f] / l[i]) : scalar_t(0);
        }
      }
    }

    // One lane writes LSE per query row
    if (col_group == 0) {
      if (l[i] > 0.0f) {
        lse[BatchHeadIdx * N + query_row] = m[i] + logf(l[i]);
      } else {
        lse[BatchHeadIdx * N + query_row] = -INFINITY;
      }
    }
  }
}



/**
 * Configures dynamic shared memory (opting into >48 KiB when required) and launches
 * FlashAttentionForwardKernel_MatMul with grid ((N + FBR - 1) / FBR, B * H).
 *
 * Args:
 *   q, k, v: Input query, key, and value CudaArrays of shape (B, H, N, D).
 *   out: Output attention CudaArray of shape (B, H, N, D).
 *   lse: Output log-sum-exp CudaArray of shape (B, H, N).
 *   B, H, N, D: Tensor dimensions.
 *   causal: Whether to apply causal attention masking.
 */
template <int FBR, int FBC, int FTHREADS, int D_PAD, bool PV_VEC4 = false,
          int LANES_PER_ROW = 16>
void LaunchFlashAttentionForward(
    const CudaArray& q, const CudaArray& k, const CudaArray& v,
    CudaArray* out, CudaArray* lse,
    uint32_t B, uint32_t H, uint32_t N, uint32_t D, bool causal) {

  constexpr bool USE_K_SWIZZLE =
      (D_PAD == 256) || ((D_PAD == 128 || D_PAD == 64) && FBR >= 32 && FBC >= 32);
  constexpr int K_STRIDE = D_PAD + (USE_K_SWIZZLE ? 0 : 4);
  constexpr size_t smem_bytes =
      ((size_t)FBR * D_PAD + (size_t)FBC * K_STRIDE + (size_t)FBC * D_PAD) *
      sizeof(scalar_t);

  auto kernel = FlashAttentionForwardKernel_MatMul<
      FBR, FBC, FTHREADS, D_PAD, PV_VEC4, LANES_PER_ROW>;
  if (smem_bytes > 48 * 1024) {
    cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
  }

  dim3 grid((N + FBR - 1) / FBR, B * H);
  dim3 block(FTHREADS);

  kernel<<<grid, block, smem_bytes>>>(
      q.ptr, k.ptr, v.ptr, out->ptr, lse->ptr,
      B, H, N, D, causal);
}


/**
 * Host entry point for FlashAttention forward pass. Validates dimensions and dispatches
 * to the tuned kernel specialization based on head dimension D, sequence length N,
 * and causal mode.
 *
 * Args:
 *   q, k, v: Input query, key, and value CudaArrays of shape (B, H, N, D).
 *   out: Output attention CudaArray of shape (B, H, N, D).
 *   lse: Output log-sum-exp CudaArray of shape (B, H, N).
 *   B, H, N, D: Tensor dimensions (D must be 16, 32, 64, 128, or 256).
 *   causal: Whether to apply causal attention masking.
 *   br, bc, num_threads: Optional tile and thread-count overrides for D=128/256.
 *   pv_vec4: Unused legacy flag (vectorized P@V is enabled by default for D >= 64).
 */
void FlashAttentionForward_MatMul(
    const CudaArray& q, const CudaArray& k, const CudaArray& v,
    CudaArray* out, CudaArray* lse,
    uint32_t B, uint32_t H, uint32_t N, uint32_t D, bool causal,
    int br, int bc, int num_threads, bool pv_vec4) {

  if (D == 0 || N == 0 || B == 0 || H == 0) {
    throw std::runtime_error("FlashAttention requires positive B, H, N, D");
  }
  // PV_VEC4 is now enabled by default for D=64, 128, 256.
  (void)pv_vec4;

  switch (D) {
    case 16:
      if (N >= 512) {
        LaunchFlashAttentionForward<32, 32, 128, 16>(
            q, k, v, out, lse, B, H, N, D, causal);
      } else {
        LaunchFlashAttentionForward<16, 16, 128, 16>(
            q, k, v, out, lse, B, H, N, D, causal);
      }
      return;
    case 32:
      if (N >= 512) {
        LaunchFlashAttentionForward<32, 32, 128, 32>(
            q, k, v, out, lse, B, H, N, D, causal);
      } else {
        LaunchFlashAttentionForward<16, 32, 128, 32>(
            q, k, v, out, lse, B, H, N, D, causal);
      }
      return;
    case 64:
      if (N <= 128 || (N <= 512 && causal)) {
        LaunchFlashAttentionForward<16, 32, 128, 64, true, 16>(
            q, k, v, out, lse, B, H, N, D, causal);
      } else if (N <= 256) {
        LaunchFlashAttentionForward<32, 32, 256, 64, true, 16>(
            q, k, v, out, lse, B, H, N, D, causal);
      } else {
        // 64x32 with K-swizzle uses exact 32 KiB SMEM -> 2 blocks/SM (16 warps/SM)
        // and halves global K/V reads for N >= 512.
        LaunchFlashAttentionForward<64, 32, 256, 64, true, 16>(
            q, k, v, out, lse, B, H, N, D, causal);
      }
      return;
    case 128:
      // Default AUTO path: use 64x32 (256 threads, 64 KiB dynamic SMEM) for N >= 512
      // to double warps/SM and halve HBM K/V reads.
      if (br == 32 && bc == 32 && num_threads == 128) {
        if (N <= 256) {
          LaunchFlashAttentionForward<16, 32, 128, 128, true, 16>(
              q, k, v, out, lse, B, H, N, D, causal);
        } else {
          LaunchFlashAttentionForward<64, 32, 256, 128, true, 16>(
              q, k, v, out, lse, B, H, N, D, causal);
        }
      } else if (br == 16 && bc == 32 && num_threads == 128) {
        LaunchFlashAttentionForward<16, 32, 128, 128, true>(
            q, k, v, out, lse, B, H, N, D, causal);
      } else if (br == 32 && bc == 16 && num_threads == 128) {
        LaunchFlashAttentionForward<32, 16, 128, 128, true>(
            q, k, v, out, lse, B, H, N, D, causal);
      } else if (br == 16 && bc == 16 && num_threads == 128) {
        LaunchFlashAttentionForward<16, 16, 128, 128, true>(
            q, k, v, out, lse, B, H, N, D, causal);
      } else {
        throw std::runtime_error("Unsupported D=128 forward tile configuration");
      }
      return;
    case 256:
      // Default AUTO path: use 32x16 (128 threads, 64 KiB dynamic SMEM) for N >= 512
      // to double ROWS_PER_THREAD (2->4) and halve both HBM K/V reads and V_shared reads.
      if (br == 32 && bc == 32 && num_threads == 128) {
        if (N <= 256) {
          LaunchFlashAttentionForward<16, 16, 128, 256, true, 16>(
              q, k, v, out, lse, B, H, N, D, causal);
        } else {
          LaunchFlashAttentionForward<32, 16, 128, 256, true, 16>(
              q, k, v, out, lse, B, H, N, D, causal);
        }
      } else if (br == 16 && bc == 16 && num_threads == 128) {
        LaunchFlashAttentionForward<16, 16, 128, 256, true, 16>(
            q, k, v, out, lse, B, H, N, D, causal);
      } else if (br == 8 && bc == 16 && num_threads == 64) {
        LaunchFlashAttentionForward<8, 16, 64, 256, true>(
            q, k, v, out, lse, B, H, N, D, causal);
      } else {
        throw std::runtime_error("Unsupported D=256 forward tile configuration");
      }
      return;
    default:
      throw std::runtime_error(
          "Unsupported FlashAttention head dimension D; expected 16, 32, 64, 128, or 256");
  }
}


/**
 * Tiled FP32 FlashAttention backward CUDA kernel for small-to-medium head dimensions.
 * Each block owns a BC-row K/V tile in shared memory and iterates over BR-row Q/dO tiles,
 * recomputing P and dS on-chip, accumulating dK/dV in registers, and accumulating dQ
 * across blocks with atomicAdd.
 *
 * Template Args:
 *   BR, BC: Query and key/value tile sizes.
 *   TM, TN: Per-thread register tile dimensions.
 *   NUM_THREADS: Number of threads per block.
 *   USE_FMA: If true, uses fused multiply-add (fmaf) instructions.
 *   D_PAD: Padded head dimension.
 *
 * Args:
 *   q, k, v, o, lse, dO: Forward inputs/outputs and upstream gradient.
 *   dq, dk, dv: Output gradient tensors of shape (B, H, N, D) (dq must be zero-initialized).
 *   delta: Precomputed rowsum(dO * O) buffer of shape (B, H, N).
 *   B, H, N, D: Tensor dimensions.
 *   causal: Whether causal attention masking is enabled.
 */
template <int BR, int BC, int TM, int TN, int NUM_THREADS, bool USE_FMA, int D_PAD>
__global__ void FlashAttentionBackwardKernel_MatMul(
    const scalar_t* q, const scalar_t* k, const scalar_t* v,
    const scalar_t* o, const scalar_t* lse, const scalar_t* dO,
    scalar_t* dq, scalar_t* dk, scalar_t* dv,
    const scalar_t* delta,
    size_t B, size_t H, size_t N, size_t D, bool causal) {

  // Each thread computes a 4x4 matrix tile

  constexpr int NUM_WARPS = NUM_THREADS / WARP_SIZE;
  static_assert(NUM_THREADS % WARP_SIZE == 0);
  static_assert(BR % NUM_WARPS == 0);
  static_assert(BC % NUM_WARPS == 0);
  constexpr int GEMM_THREADS = (BR / TM) * (BC / TN);

  // Ensure the matrix dimensions are compatible with tiling
  static_assert(BR % TM == 0, "BR must be divisible by TM");
  static_assert(BC % TN == 0, "BC must be divisible by TN");
  static_assert(BC % TM == 0, "BC must be divisible by TM");
  static_assert(D_PAD % TN == 0, "D_PAD must be divisible by TN");

  // Ensure enough threads exist to compute all S and dP tiles
  static_assert(GEMM_THREADS <= NUM_THREADS,
                "Not enough threads for S and dP tiles");

  constexpr int GRAD_COL_TILES = D_PAD / TN;
  constexpr int GRAD_ROW_TILES = BC / TM;
  constexpr int GRAD_TILES = GRAD_ROW_TILES * GRAD_COL_TILES;

  constexpr int DQ_ROW_TILES = BR / TM;
  constexpr int DQ_TILES = DQ_ROW_TILES * GRAD_COL_TILES;

  // Maximum number of dK/dV tiles assigned to each thread
  constexpr int GRAD_OWNED =
      (GRAD_TILES + NUM_THREADS - 1) / NUM_THREADS;

  constexpr int ROWS_PER_WARP = BC / NUM_WARPS;
  constexpr int FEATURES_PER_ROW = (D_PAD + WARP_SIZE - 1) / WARP_SIZE;
  size_t tileIdx = blockIdx.x;
  size_t BatchHeadIdx = blockIdx.y;
  size_t tid = threadIdx.x;
  size_t warp_id = tid / WARP_SIZE;
  size_t lane_id = tid % WARP_SIZE;
  size_t base = BatchHeadIdx * N * D;
  size_t Tr = (N + BR - 1) / BR;
  size_t kv_start = tileIdx * BC;

  const float scale = rsqrtf((float)D);

  // Load K and V tiles into shared memory
  __shared__ scalar_t Kj[BC][D_PAD + 1];
  __shared__ scalar_t Vj[BC][D_PAD + 1];
  
  // Each thread accumulates its assigned dK and dV tiles
  // Accumulators persist across all query tiles
  float dKj[GRAD_OWNED][TM][TN] = {};
  float dVj[GRAD_OWNED][TM][TN] = {};
  
  for (size_t r = 0; r < ROWS_PER_WARP; r++) {
    size_t kv_row = kv_start + warp_id * ROWS_PER_WARP + r;
    size_t shared_row = warp_id * ROWS_PER_WARP + r;

    for (size_t f = 0; f < FEATURES_PER_ROW; f++) {
      size_t kv_feature = f * WARP_SIZE + lane_id;

      if (kv_feature < D && kv_row < N) {
        Kj[shared_row][kv_feature] = k[base + kv_row * D + kv_feature];
        Vj[shared_row][kv_feature] = v[base + kv_row * D + kv_feature];
      } else if (kv_feature < D_PAD) {
        Kj[shared_row][kv_feature] = 0.0f;
        Vj[shared_row][kv_feature] = 0.0f;
      }

    }
  }
  __syncthreads();

  __shared__ scalar_t Qi[BR][D_PAD];
  __shared__ scalar_t dOi[BR][D_PAD];
  __shared__ scalar_t Li[BR];
  __shared__ scalar_t Di[BR];

  __shared__ float Pi[BR][BC];
  __shared__ float dSi[BR][BC];

  size_t BR_ROWS_PER_WARP = BR / NUM_WARPS;

  size_t first_q_tile; 
  if (causal) {
    first_q_tile = kv_start / BR;
  } else { 
    first_q_tile = 0;
  }

  // Load Li, Di, Qi, dOi
  for (size_t i = first_q_tile; i < Tr; i++) {
    for (size_t r = 0; r < BR_ROWS_PER_WARP; r++) {
      size_t shared_row = warp_id * BR_ROWS_PER_WARP + r;
      size_t global_row = i * BR + warp_id * BR_ROWS_PER_WARP + r;

      if (lane_id == 0) {
        if (global_row < N) {
          Li[shared_row] = lse[BatchHeadIdx * N + global_row];
          Di[shared_row] = delta[BatchHeadIdx * N + global_row];
        } else {
          Li[shared_row] = 0.0f;
          Di[shared_row] = 0.0f;
        }
      }

      for (size_t f = 0; f < FEATURES_PER_ROW; f++) {
        size_t feature = f * WARP_SIZE + lane_id;

        // With D=16, lanes 16..31 must not write past the row.
        if (feature >= D_PAD) continue;

        if (global_row < N && feature < D) {
          Qi[shared_row][feature] = q[base + global_row * D + feature];
          dOi[shared_row][feature] = dO[base + global_row * D + feature];
        } else {
          Qi[shared_row][feature] = 0.0f;
          dOi[shared_row][feature] = 0.0f;
        }
      }
    }
    __syncthreads();

    // Compute S = Q @ K^T and dP = dO @ V^T
    if (tid < GEMM_THREADS) {

      // Starting row and column of the output tile this thread owns
      int tile_row = tid / (BC / TN);
      int tile_col = tid % (BC / TN);
      int row_base = tile_row * TM;
      int col_base = tile_col * TN;

      // Accumulate attention scores and dP in registers
      float scores[TM][TN] = {};
      float dP[TM][TN] = {};

      for (int f = 0; f < D_PAD; f++) {
        // Load query and key values
        float qr[TM], dOr[TM];
        float kr[TN], vr[TN];
        for (int r = 0; r < TM; r++) {
          qr[r] = Qi[row_base + r][f];
          dOr[r] = dOi[row_base + r][f];
        }
        for (int c = 0; c < TN; c++) {
          kr[c] = Kj[col_base + c][f];
          vr[c] = Vj[col_base + c][f];
        }

        // Update S and dP
        for (int r = 0; r < TM; r++) {
          for (int c = 0; c < TN; c++) {
            scores[r][c] = USE_FMA ? fmaf(qr[r], kr[c], scores[r][c]) : scores[r][c] + qr[r] * kr[c];
            dP[r][c] = USE_FMA ? fmaf(dOr[r], vr[c], dP[r][c]) : dP[r][c] + dOr[r] * vr[c];
          }
        }
      }

      // Convert S and dP into P and dS
      for (int r = 0; r < TM; r++) {
        int qr = row_base + r;
        size_t query_row = i * BR + qr;

        for (int c = 0; c < TN; c++) {
          int j = col_base + c;
          size_t kv_row = kv_start + j;

          bool valid = query_row < N && kv_row < N;
          bool causal_diag = causal && (i * BR < kv_start + BC - 1);
          if (causal_diag) {
            valid = valid && (kv_row <= query_row);
          }

          float P = 0.0f;
          float dS = 0.0f;

          if (valid) {
            float score = scores[r][c] * scale;
            P = __expf(score - Li[qr]);

            dS = P * (dP[r][c] - Di[qr]);
          }

          // Store results for the gradient matrix multiplications
          Pi[qr][j] = P;
          dSi[qr][j] = dS;
        }
      }
    }
    __syncthreads();

    // dK = dS^T @ Q and dV = P^T @ dO
    for (int tile = tid; tile < GRAD_TILES; tile += blockDim.x) {
      int tile_row = tile / GRAD_COL_TILES;
      int tile_col = tile % GRAD_COL_TILES;
      int row_base = tile_row * TM;
      int col_base = tile_col * TN;

      float dk_tile[TM][TN] = {};
      float dv_tile[TM][TN] = {};

      for (int qr = 0; qr < BR; qr++) {
        float dS[TM], P[TM];
        float qv[TN], dOv[TN];

        for (int r = 0; r < TM; r++) {
          dS[r] = dSi[qr][row_base + r];
          P[r] = Pi[qr][row_base + r];
        }

        for (int c = 0; c < TN; c++) {
          qv[c] = Qi[qr][col_base + c];
          dOv[c] = dOi[qr][col_base + c];
        }

        // Update dK and dV
        for (int r = 0; r < TM; r++) {
          for (int c = 0; c < TN; c++) {
            dk_tile[r][c] = USE_FMA ? fmaf(dS[r], qv[c], dk_tile[r][c]) : dk_tile[r][c] + dS[r] * qv[c];
            dv_tile[r][c] = USE_FMA ? fmaf(P[r], dOv[c], dv_tile[r][c]) : dv_tile[r][c] + P[r] * dOv[c];
          }
        }
      }

      int ind = tile / blockDim.x;

      // Accumulate gradients across all query tiles
      for (int r = 0; r < TM; r++) {
        for (int c = 0; c < TN; c++) {
          dKj[ind][r][c] += dk_tile[r][c] * scale;
          dVj[ind][r][c] += dv_tile[r][c];
        }
      }
    }

    // dQ = dS @ K
    for (int tile = tid; tile < DQ_TILES; tile += blockDim.x) {
      int tile_row = tile / GRAD_COL_TILES;
      int tile_col = tile % GRAD_COL_TILES;
      int row_base = tile_row * TM;
      int col_base = tile_col * TN;

      float dq_tile[TM][TN] = {};

      for (int j = 0; j < BC; j++) {
        float dS[TM];
        float kv[TN];

        for (int r = 0; r < TM; r++) {
          dS[r] = dSi[row_base + r][j];
        }

        for (int c = 0; c < TN; c++) {
          kv[c] = Kj[j][col_base + c];
        }

        // Update dQ
        for (int r = 0; r < TM; r++) {
          for (int c = 0; c < TN; c++) {
            dq_tile[r][c] = USE_FMA ? fmaf(dS[r], kv[c], dq_tile[r][c]) : dq_tile[r][c] + dS[r] * kv[c];
          }
        }
      }

      // Accumulate dQ across K/V tiles
      for (int r = 0; r < TM; r++) {
        size_t query_row = i * BR + row_base + r;

        if (query_row >= N) continue;

        if (causal && query_row < kv_start) continue;

        for (int c = 0; c < TN; c++) {
          int feature = col_base + c;
          if (feature >= D) continue;
          size_t idx = base + query_row * D + feature;

          atomicAdd(&dq[idx], dq_tile[r][c] * scale);
        }
      }
    }
    __syncthreads();
  }

  // Store dK and dV
  for (int tile = tid; tile < GRAD_TILES; tile += blockDim.x) {
    int tile_row = tile / GRAD_COL_TILES;
    int tile_col = tile % GRAD_COL_TILES;
    int row_base = tile_row * TM;
    int col_base = tile_col * TN;

    // Index of this tile in the thread's accumulators
    int ind = tile / blockDim.x;
      
    // Write the accumulated dK and dV tiles
    for (int r = 0; r < TM; r++) {
      size_t kv_row = kv_start + row_base + r;

      if (kv_row >= N) continue;

      for (int c = 0; c < TN; c++) {
        int feature = col_base + c;
        if (feature >= D) continue;
        size_t idx = base + kv_row * D + feature;

        dk[idx] = dKj[ind][r][c];
        dv[idx] = dVj[ind][r][c];
      }
    }
  }
}



/**
 * Returns a cached GPU workspace buffer for the backward delta vector, growing the
 * allocation only when required_elems exceeds the current capacity to avoid per-call
 * cudaMalloc/cudaFree overhead.
 *
 * Args:
 *   required_elems: Minimum number of scalar_t elements needed (B * H * N).
 *
 * Returns:
 *   Device pointer to a buffer of at least required_elems scalar_t values.
 */
static scalar_t* GetDeltaWorkspace(size_t required_elems) {
  static scalar_t* ptr = nullptr;
  static size_t capacity = 0;
  if (required_elems > capacity) {
    if (ptr != nullptr) {
      cudaFree(ptr);
      ptr = nullptr;
    }
    cudaError_t err = cudaMalloc(&ptr, required_elems * sizeof(scalar_t));
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    capacity = required_elems;
  }
  return ptr;
}

/**
 * Head-dimension-tiled (D-tiled) FP32 FlashAttention backward CUDA kernel for larger head
 * dimensions (D = 64, 128, 256). Streams the feature dimension in BD-sized chunks using
 * float4 loads in Pass 1 (S and dP) and reverses the chunk order in Pass 2 (dK, dV, dQ)
 * to reuse the final Pass-1 chunk directly from shared memory.
 *
 * Template Args:
 *   BR, BC: Query and key/value tile sizes.
 *   BD: Feature-dimension streaming chunk width.
 *   TM, TN: Per-thread register tile dimensions.
 *   NUM_THREADS: Number of threads per block.
 *   D_PAD: Padded head dimension.
 *
 * Args:
 *   q, k, v, o, lse, dO: Forward inputs/outputs and upstream gradient.
 *   dq, dk, dv: Output gradient tensors of shape (B, H, N, D) (dq must be zero-initialized).
 *   delta: Precomputed rowsum(dO * O) buffer of shape (B, H, N).
 *   B, H, N, D: Tensor dimensions.
 *   causal: Whether causal attention masking is enabled.
 */
template <int BR, int BC, int BD, int TM, int TN, int NUM_THREADS, int D_PAD>
__global__ void FlashAttentionBackwardKernel_DTiled(
    const scalar_t* q, const scalar_t* k, const scalar_t* v,
    const scalar_t* o, const scalar_t* lse, const scalar_t* dO,
    scalar_t* dq, scalar_t* dk, scalar_t* dv,
    const scalar_t* delta,
    size_t B, size_t H, size_t N, size_t D, bool causal) {

  static_assert(NUM_THREADS % WARP_SIZE == 0);
  static_assert(D_PAD % BD == 0);
  static_assert(BD % 4 == 0);
  static_assert(BR % TM == 0 && BC % TN == 0 && BC % TM == 0 && BD % TN == 0);

  constexpr int D_CHUNKS = D_PAD / BD;
  constexpr int GEMM_THREADS = (BR / TM) * (BC / TN);
  static_assert(GEMM_THREADS <= NUM_THREADS);

  constexpr int CHUNK_COL_TILES = BD / TN;
  constexpr int CHUNK_GRAD_TILES = (BC / TM) * CHUNK_COL_TILES;
  constexpr int CHUNK_DQ_TILES = (BR / TM) * CHUNK_COL_TILES;
  constexpr int GRAD_OWNED_PER_CHUNK =
      (CHUNK_GRAD_TILES + NUM_THREADS - 1) / NUM_THREADS;

  const size_t tileIdx = blockIdx.x;
  const size_t BatchHeadIdx = blockIdx.y;
  const int tid = threadIdx.x;
  const size_t base = BatchHeadIdx * N * D;
  const size_t Tr = (N + BR - 1) / BR;
  const size_t kv_start = tileIdx * BC;
  const float scale = rsqrtf((float)D);

  // Compact shared memory: BD=32 chunks + Pi/dSi
  constexpr int BD_STRIDE = BD + 4;  // 16-byte aligned + bank-conflict padding
  __shared__ __align__(16) scalar_t Kj[BC][BD_STRIDE];
  __shared__ __align__(16) scalar_t Vj[BC][BD_STRIDE];
  __shared__ __align__(16) scalar_t Qi[BR][BD_STRIDE];
  __shared__ __align__(16) scalar_t dOi[BR][BD_STRIDE];
  __shared__ float Pi[BR][BC + 1];
  __shared__ float dSi[BR][BC + 1];
  __shared__ float Li[BR];
  __shared__ float Di[BR];

  // Persistent dK/dV accumulators across all query tiles
  float dKj[D_CHUNKS][GRAD_OWNED_PER_CHUNK][TM][TN] = {};
  float dVj[D_CHUNKS][GRAD_OWNED_PER_CHUNK][TM][TN] = {};

  const size_t first_q_tile = causal ? (kv_start / BR) : 0;

  constexpr int BD_VEC4 = BD / 4;
  constexpr int KV_VEC4_ELEMS = BC * BD_VEC4;
  constexpr int Q_VEC4_ELEMS = BR * BD_VEC4;

  for (size_t i = first_q_tile; i < Tr; i++) {
    const size_t q_start = i * BR;

    // Load Li and Di
    if (tid < BR) {
      const size_t global_row = q_start + tid;
      if (global_row < N) {
        Li[tid] = lse[BatchHeadIdx * N + global_row];
        Di[tid] = delta[BatchHeadIdx * N + global_row];
      } else {
        Li[tid] = 0.0f;
        Di[tid] = 0.0f;
      }
    }

    // Pass 1: Stream D in BD-sized chunks to compute S = Q@K^T and dP = dO@V^T
    float scores[TM][TN] = {};
    float dP[TM][TN] = {};

    const int s_tile_row = tid / (BC / TN);
    const int s_tile_col = tid % (BC / TN);
    const int s_row_base = s_tile_row * TM;
    const int s_col_base = s_tile_col * TN;

    for (int d_chunk = 0; d_chunk < D_CHUNKS; d_chunk++) {
      const int d0 = d_chunk * BD;

      for (int idx = tid; idx < KV_VEC4_ELEMS; idx += NUM_THREADS) {
        const int r = idx / BD_VEC4;
        const int d4 = (idx % BD_VEC4) * 4;
        const size_t kv_row = kv_start + r;
        float4 kv, vv;
        if (kv_row < N) {
          kv = *reinterpret_cast<const float4*>(k + base + kv_row * D + d0 + d4);
          vv = *reinterpret_cast<const float4*>(v + base + kv_row * D + d0 + d4);
        } else {
          kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        *reinterpret_cast<float4*>(&Kj[r][d4]) = kv;
        *reinterpret_cast<float4*>(&Vj[r][d4]) = vv;
      }

      for (int idx = tid; idx < Q_VEC4_ELEMS; idx += NUM_THREADS) {
        const int r = idx / BD_VEC4;
        const int d4 = (idx % BD_VEC4) * 4;
        const size_t q_row = q_start + r;
        float4 qv, dov;
        if (q_row < N) {
          qv = *reinterpret_cast<const float4*>(q + base + q_row * D + d0 + d4);
          dov = *reinterpret_cast<const float4*>(dO + base + q_row * D + d0 + d4);
        } else {
          qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          dov = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        *reinterpret_cast<float4*>(&Qi[r][d4]) = qv;
        *reinterpret_cast<float4*>(&dOi[r][d4]) = dov;
      }
      __syncthreads();

      if (tid < GEMM_THREADS) {
        #pragma unroll
        for (int f = 0; f < BD; f += 4) {
          float4 qr[TM], dOr[TM];
          float4 kr[TN], vr[TN];
          #pragma unroll
          for (int r = 0; r < TM; r++) {
            qr[r] = *reinterpret_cast<const float4*>(&Qi[s_row_base + r][f]);
            dOr[r] = *reinterpret_cast<const float4*>(&dOi[s_row_base + r][f]);
          }
          #pragma unroll
          for (int c = 0; c < TN; c++) {
            kr[c] = *reinterpret_cast<const float4*>(&Kj[s_col_base + c][f]);
            vr[c] = *reinterpret_cast<const float4*>(&Vj[s_col_base + c][f]);
          }
          #pragma unroll
          for (int r = 0; r < TM; r++) {
            #pragma unroll
            for (int c = 0; c < TN; c++) {
              float s_acc = scores[r][c];
              s_acc = fmaf(qr[r].x, kr[c].x, s_acc);
              s_acc = fmaf(qr[r].y, kr[c].y, s_acc);
              s_acc = fmaf(qr[r].z, kr[c].z, s_acc);
              s_acc = fmaf(qr[r].w, kr[c].w, s_acc);
              scores[r][c] = s_acc;

              float dp_acc = dP[r][c];
              dp_acc = fmaf(dOr[r].x, vr[c].x, dp_acc);
              dp_acc = fmaf(dOr[r].y, vr[c].y, dp_acc);
              dp_acc = fmaf(dOr[r].z, vr[c].z, dp_acc);
              dp_acc = fmaf(dOr[r].w, vr[c].w, dp_acc);
              dP[r][c] = dp_acc;
            }
          }
        }
      }
      __syncthreads();
    }

    // Compute P and dS into shared memory
    if (tid < GEMM_THREADS) {
      const bool causal_diag = causal && (q_start < kv_start + BC - 1);
      #pragma unroll
      for (int r = 0; r < TM; r++) {
        const int qr = s_row_base + r;
        const size_t query_row = q_start + qr;
        const float l_val = Li[qr];
        const float d_val = Di[qr];
        #pragma unroll
        for (int c = 0; c < TN; c++) {
          const int j = s_col_base + c;
          const size_t kv_row = kv_start + j;
          bool valid = (query_row < N) && (kv_row < N);
          if (causal_diag) {
            valid = valid && (kv_row <= query_row);
          }
          float P_val = 0.0f;
          float dS_val = 0.0f;
          if (valid) {
            P_val = __expf(scores[r][c] * scale - l_val);
            dS_val = P_val * (dP[r][c] - d_val);
          }
          Pi[qr][j] = P_val;
          dSi[qr][j] = dS_val;
        }
      }
    }
    __syncthreads();

    // Pass 2: Stream D in reverse order so the last chunk from Pass 1
    // (d_chunk == D_CHUNKS - 1) is reused directly from SMEM without reloading.
    for (int d_chunk = D_CHUNKS - 1; d_chunk >= 0; d_chunk--) {
      const int d0 = d_chunk * BD;

      if (d_chunk != D_CHUNKS - 1) {
        for (int idx = tid; idx < KV_VEC4_ELEMS; idx += NUM_THREADS) {
          const int r = idx / BD_VEC4;
          const int d4 = (idx % BD_VEC4) * 4;
          const size_t kv_row = kv_start + r;
          float4 kv = (kv_row < N)
              ? *reinterpret_cast<const float4*>(k + base + kv_row * D + d0 + d4)
              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          *reinterpret_cast<float4*>(&Kj[r][d4]) = kv;
        }

        for (int idx = tid; idx < Q_VEC4_ELEMS; idx += NUM_THREADS) {
          const int r = idx / BD_VEC4;
          const int d4 = (idx % BD_VEC4) * 4;
          const size_t q_row = q_start + r;
          float4 qv, dov;
          if (q_row < N) {
            qv = *reinterpret_cast<const float4*>(q + base + q_row * D + d0 + d4);
            dov = *reinterpret_cast<const float4*>(dO + base + q_row * D + d0 + d4);
          } else {
            qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            dov = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          }
          *reinterpret_cast<float4*>(&Qi[r][d4]) = qv;
          *reinterpret_cast<float4*>(&dOi[r][d4]) = dov;
        }
        __syncthreads();
      }

      // dK += (dS^T @ Q) * scale, dV += P^T @ dO
      for (int tile = tid; tile < CHUNK_GRAD_TILES; tile += NUM_THREADS) {
        const int tile_row = tile / CHUNK_COL_TILES;
        const int tile_col = tile % CHUNK_COL_TILES;
        const int row_base = tile_row * TM;
        const int col_base = tile_col * TN;

        float dk_tile[TM][TN] = {};
        float dv_tile[TM][TN] = {};

        for (int qr = 0; qr < BR; qr++) {
          float dSv[TM], Pv[TM];
          float qv[TN], dOv[TN];
          #pragma unroll
          for (int r = 0; r < TM; r++) {
            dSv[r] = dSi[qr][row_base + r];
            Pv[r] = Pi[qr][row_base + r];
          }
          #pragma unroll
          for (int c = 0; c < TN; c++) {
            qv[c] = Qi[qr][col_base + c];
            dOv[c] = dOi[qr][col_base + c];
          }
          #pragma unroll
          for (int r = 0; r < TM; r++) {
            #pragma unroll
            for (int c = 0; c < TN; c++) {
              dk_tile[r][c] = fmaf(dSv[r], qv[c], dk_tile[r][c]);
              dv_tile[r][c] = fmaf(Pv[r], dOv[c], dv_tile[r][c]);
            }
          }
        }

        const int ind = tile / NUM_THREADS;
        #pragma unroll
        for (int r = 0; r < TM; r++) {
          #pragma unroll
          for (int c = 0; c < TN; c++) {
            dKj[d_chunk][ind][r][c] += dk_tile[r][c] * scale;
            dVj[d_chunk][ind][r][c] += dv_tile[r][c];
          }
        }
      }

      // dQ += (dS @ K) * scale
      for (int tile = tid; tile < CHUNK_DQ_TILES; tile += NUM_THREADS) {
        const int tile_row = tile / CHUNK_COL_TILES;
        const int tile_col = tile % CHUNK_COL_TILES;
        const int row_base = tile_row * TM;
        const int col_base = tile_col * TN;

        float dq_tile[TM][TN] = {};
        for (int j = 0; j < BC; j++) {
          float dSv[TM], kv[TN];
          #pragma unroll
          for (int r = 0; r < TM; r++) {
            dSv[r] = dSi[row_base + r][j];
          }
          #pragma unroll
          for (int c = 0; c < TN; c++) {
            kv[c] = Kj[j][col_base + c];
          }
          #pragma unroll
          for (int r = 0; r < TM; r++) {
            #pragma unroll
            for (int c = 0; c < TN; c++) {
              dq_tile[r][c] = fmaf(dSv[r], kv[c], dq_tile[r][c]);
            }
          }
        }

        #pragma unroll
        for (int r = 0; r < TM; r++) {
          const size_t query_row = q_start + row_base + r;
          if (query_row >= N) continue;
          if (causal && query_row < kv_start) continue;
          #pragma unroll
          for (int c = 0; c < TN; c++) {
            const int feature = d0 + col_base + c;
            if (feature >= D) continue;
            atomicAdd(&dq[base + query_row * D + feature], dq_tile[r][c] * scale);
          }
        }
      }
      __syncthreads();
    }
  }

  // Write accumulated dK and dV to global memory
  for (int d_chunk = 0; d_chunk < D_CHUNKS; d_chunk++) {
    const int d0 = d_chunk * BD;
    for (int tile = tid; tile < CHUNK_GRAD_TILES; tile += NUM_THREADS) {
      const int tile_row = tile / CHUNK_COL_TILES;
      const int tile_col = tile % CHUNK_COL_TILES;
      const int row_base = tile_row * TM;
      const int col_base = tile_col * TN;
      const int ind = tile / NUM_THREADS;

      #pragma unroll
      for (int r = 0; r < TM; r++) {
        const size_t kv_row = kv_start + row_base + r;
        if (kv_row >= N) continue;
        #pragma unroll
        for (int c = 0; c < TN; c++) {
          const int feature = d0 + col_base + c;
          if (feature >= D) continue;
          const size_t idx = base + kv_row * D + feature;
          dk[idx] = dKj[d_chunk][ind][r][c];
          dv[idx] = dVj[d_chunk][ind][r][c];
        }
      }
    }
  }
}


/**
 * Launches FlashAttentionBackwardKernel_DTiled with grid ((N + BC - 1) / BC, B * H).
 *
 * Args:
 *   q, k, v, o, lse, dO: Forward inputs/outputs and upstream gradient CudaArrays.
 *   dq, dk, dv: Output gradient CudaArrays of shape (B, H, N, D).
 *   delta_ptr: Device pointer to precomputed delta buffer of shape (B, H, N).
 *   B, H, N, D: Tensor dimensions.
 *   causal: Whether causal attention masking is enabled.
 */
template <int BR, int BC, int BD, int TM, int TN, int THREADS, int D_PAD>
void LaunchFlashAttentionBackward_DTiled(
    const CudaArray& q, const CudaArray& k, const CudaArray& v,
    const CudaArray& o, const CudaArray& lse, const CudaArray& dO,
    CudaArray* dq, CudaArray* dk, CudaArray* dv,
    const scalar_t* delta_ptr,
    uint32_t B, uint32_t H, uint32_t N, uint32_t D, bool causal) {

  dim3 grid((N + BC - 1) / BC, B * H);
  FlashAttentionBackwardKernel_DTiled<
      BR, BC, BD, TM, TN, THREADS, D_PAD><<<grid, THREADS>>>(
      q.ptr, k.ptr, v.ptr, o.ptr, lse.ptr,
      dO.ptr, dq->ptr, dk->ptr, dv->ptr,
      delta_ptr, B, H, N, D, causal);
}


/**
 * Launches FlashAttentionBackwardKernel_MatMul with grid ((N + BC - 1) / BC, B * H).
 *
 * Args:
 *   q, k, v, o, lse, dO: Forward inputs/outputs and upstream gradient CudaArrays.
 *   dq, dk, dv: Output gradient CudaArrays of shape (B, H, N, D).
 *   delta_ptr: Device pointer to precomputed delta buffer of shape (B, H, N).
 *   B, H, N, D: Tensor dimensions.
 *   causal: Whether causal attention masking is enabled.
 */
template <int BR, int BC, int TM, int TN, int THREADS, bool USE_FMA, int D_PAD>
void LaunchFlashAttentionBackward_MatMul(
    const CudaArray& q, const CudaArray& k, const CudaArray& v,
    const CudaArray& o, const CudaArray& lse, const CudaArray& dO,
    CudaArray* dq, CudaArray* dk, CudaArray* dv,
    const scalar_t* delta_ptr,
    uint32_t B, uint32_t H, uint32_t N, uint32_t D,
    bool causal) {

  dim3 grid((N + BC - 1) / BC, B * H);
  FlashAttentionBackwardKernel_MatMul<
      BR, BC, TM, TN, THREADS, USE_FMA, D_PAD><<<grid, THREADS>>>(
      q.ptr, k.ptr, v.ptr, o.ptr, lse.ptr,
      dO.ptr, dq->ptr, dk->ptr, dv->ptr,
      delta_ptr, B, H, N, D, causal);
}


/**
 * Host entry point for FlashAttention backward pass. Validates dimensions, computes
 * the per-row delta vector via InitDeltaMatrixKernel, zero-initializes dq, and
 * dispatches to either the D-tiled or standard backward kernel based on (D, N, causal).
 *
 * Args:
 *   q, k, v, o, lse, dO: Forward inputs/outputs and upstream gradient CudaArrays.
 *   dq, dk, dv: Output gradient CudaArrays of shape (B, H, N, D).
 *   B, H, N, D: Tensor dimensions (D must be 16, 32, 64, 128, or 256).
 *   causal: Whether causal attention masking is enabled.
 *   br, bc, tm, tn, num_threads: Explicit tile and thread-count parameters when auto_select is false.
 *   use_fma: If true, enables fused multiply-add instructions in the standard backward kernel.
 *   auto_select: If true, automatically selects the tuned kernel and tile configuration.
 */
void FlashAttentionBackward_MatMul(
    const CudaArray& q, const CudaArray& k, const CudaArray& v,
    const CudaArray& o, const CudaArray& lse, const CudaArray& dO,
    CudaArray* dq, CudaArray* dk, CudaArray* dv,
    uint32_t B, uint32_t H, uint32_t N, uint32_t D,
    bool causal,
    int br, int bc, int tm, int tn,
    int num_threads, bool use_fma, bool auto_select) {

  if (D == 0 || N == 0 || B == 0 || H == 0) {
    throw std::runtime_error("FlashAttention requires positive B, H, N, D");
  }

  if (!(D == 16 || D == 32 || D == 64 || D == 128 || D == 256)) {
    throw std::runtime_error(
        "Unsupported FlashAttention head dimension D; expected 16, 32, 64, 128, or 256");
  }

  dim3 delta_grid((N + DELTA_WARPS - 1) / DELTA_WARPS, B * H);
  dim3 delta_block(DELTA_THREADS);
  scalar_t* delta_ptr = GetDeltaWorkspace((size_t)B * H * N);

  InitDeltaMatrixKernel<<<delta_grid, delta_block>>>(
      dO.ptr, o.ptr, delta_ptr, B, H, N, D);

  cudaMemset(dq->ptr, 0, (size_t)B * H * N * D * sizeof(scalar_t));

  #define LAUNCH_FIXED_DIM(R, C, M, T, THREADS, DIM) \
    do { \
      if (!auto_select && \
          !(br == R && bc == C && tm == M && tn == T && num_threads == THREADS)) \
        throw std::runtime_error("Unsupported explicit tile configuration for this D"); \
      if (use_fma) \
        LaunchFlashAttentionBackward_MatMul<R,C,M,T,THREADS,true,DIM>( \
            q,k,v,o,lse,dO,dq,dk,dv,delta_ptr,B,H,N,D,causal); \
      else \
        LaunchFlashAttentionBackward_MatMul<R,C,M,T,THREADS,false,DIM>( \
            q,k,v,o,lse,dO,dq,dk,dv,delta_ptr,B,H,N,D,causal); \
      return; \
    } while (false)

  switch (D) {
    case 16:
      if (auto_select && N >= 512) {
        LAUNCH_FIXED_DIM(32, 32, 4, 2, 128, 16);
      }
      LAUNCH_FIXED_DIM(16, 16, 4, 4, 128, 16);
    case 32:
      if (auto_select && N >= 512) {
        LAUNCH_FIXED_DIM(32, 32, 4, 2, 128, 32);
      }
      LAUNCH_FIXED_DIM(16, 16, 4, 4, 128, 32);
    case 64:
      if (auto_select && N >= 1024) {
        // BD=64 with D=64 (D_CHUNKS=1): zero Pass-2 reloads, float4 loads, 100% thread utilization.
        LaunchFlashAttentionBackward_DTiled<32, 32, 64, 4, 2, 128, 64>(
            q, k, v, o, lse, dO, dq, dk, dv, delta_ptr, B, H, N, D, causal);
        return;
      }
      if (N <= 128 || (N <= 512 && N > 256 && causal)) {
        LAUNCH_FIXED_DIM(32, 16, 4, 2, 128, 64);
      } else if (N <= 256) {
        LAUNCH_FIXED_DIM(32, 16, 2, 2, 128, 64);
      } else if (N <= 512 || (N <= 1024 && causal)) {
        LAUNCH_FIXED_DIM(32, 16, 4, 4, 128, 64);
      } else {
        LAUNCH_FIXED_DIM(16, 32, 4, 4, 128, 64);
      }
    case 128:
      if (auto_select) {
        if (causal && N <= 512) {
          LaunchFlashAttentionBackward_DTiled<32, 16, 32, 2, 2, 128, 128>(
              q, k, v, o, lse, dO, dq, dk, dv, delta_ptr, B, H, N, D, causal);
        } else {
          // BD=64 (D_CHUNKS=2) + reverse Pass 2 cuts Pass-2 reloads from 4 -> 1.
          LaunchFlashAttentionBackward_DTiled<32, 32, 64, 4, 2, 128, 128>(
              q, k, v, o, lse, dO, dq, dk, dv, delta_ptr, B, H, N, D, causal);
        }
        return;
      }
      if (br == 16 && bc == 16 && tm == 2 && tn == 2 && num_threads == 256)
        LAUNCH_FIXED_DIM(16, 16, 2, 2, 256, 128);
      if (br == 16 && bc == 16 && tm == 2 && tn == 2 && num_threads == 128)
        LAUNCH_FIXED_DIM(16, 16, 2, 2, 128, 128);
      if (br == 16 && bc == 16 && num_threads == 128) {
        if (tm == 2 && tn == 4) LAUNCH_FIXED_DIM(16, 16, 2, 4, 128, 128);
        if (tm == 4 && tn == 4) LAUNCH_FIXED_DIM(16, 16, 4, 4, 128, 128);
      }
      throw std::runtime_error("Unsupported D=128 backward tile configuration");
    case 256:
      if (auto_select) {
        if (causal && N <= 512) {
          LaunchFlashAttentionBackward_DTiled<32, 16, 32, 2, 2, 128, 256>(
              q, k, v, o, lse, dO, dq, dk, dv, delta_ptr, B, H, N, D, causal);
        } else {
          // BD=64 (D_CHUNKS=4) + reverse Pass 2 cuts Pass-2 reloads from 8 -> 3.
          LaunchFlashAttentionBackward_DTiled<32, 32, 64, 4, 2, 128, 256>(
              q, k, v, o, lse, dO, dq, dk, dv, delta_ptr, B, H, N, D, causal);
        }
        return;
      }
      if (br == 8 && bc == 8 && tm == 1 && tn == 1 && num_threads == 256)
        LAUNCH_FIXED_DIM(8, 8, 1, 1, 256, 256);
      if (br == 8 && bc == 8 && tm == 1 && tn == 1 && num_threads == 128)
        LAUNCH_FIXED_DIM(8, 8, 1, 1, 128, 256);
      if (br == 8 && bc == 8 && num_threads == 128) {
        if (tm == 1 && tn == 2) LAUNCH_FIXED_DIM(8, 8, 1, 2, 128, 256);
        if (tm == 2 && tn == 2) LAUNCH_FIXED_DIM(8, 8, 2, 2, 128, 256);
      }
      throw std::runtime_error("Unsupported D=256 backward tile configuration");
    default:
      throw std::runtime_error("Unsupported FlashAttention head dimension");
  }

  #undef LAUNCH_FIXED_DIM
  
}
}  // namespace cuda
}  // namespace needle

PYBIND11_MODULE(ndarray_backend_cuda, m) {
  namespace py = pybind11;
  using namespace needle;
  using namespace cuda;

  m.attr("__device_name__") = "cuda";
  m.attr("__tile_size__") = TILE;

  py::class_<CudaArray>(m, "Array")
      .def(py::init<size_t>(), py::return_value_policy::take_ownership)
      .def_readonly("size", &CudaArray::size)
      .def("ptr", &CudaArray::ptr_as_int);

  // return numpy array, copying from CPU
  m.def("to_numpy", [](const CudaArray& a, std::vector<size_t> shape, std::vector<size_t> strides,
                       size_t offset) {
    std::vector<size_t> numpy_strides = strides;
    std::transform(numpy_strides.begin(), numpy_strides.end(), numpy_strides.begin(),
                   [](size_t& c) { return c * ELEM_SIZE; });

    // copy memory to host
    scalar_t* host_ptr = (scalar_t*)std::malloc(a.size * ELEM_SIZE);
    if (host_ptr == 0) throw std::bad_alloc();
    cudaError_t err = cudaMemcpy(host_ptr, a.ptr, a.size * ELEM_SIZE, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));

    // return numpy array
    py::capsule deallocate_buffer(host_ptr, [](void* p) { free(p); });
    return py::array_t<scalar_t>(shape, numpy_strides, host_ptr + offset, deallocate_buffer);
  });

  // copy numpy array to GPU
  m.def("from_numpy", [](py::array_t<scalar_t> a, CudaArray* out) {
    cudaError_t err =
        cudaMemcpy(out->ptr, a.request().ptr, out->size * ELEM_SIZE, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
  });

  m.def("fill", Fill);
  m.def("compact", Compact);
  m.def("ewise_setitem", EwiseSetitem);
  m.def("scalar_setitem", ScalarSetitem);
  m.def("ewise_add", EwiseAdd);
  m.def("scalar_add", ScalarAdd);

  m.def("ewise_mul", EwiseMul);
  m.def("scalar_mul", ScalarMul);
  m.def("ewise_div", EwiseDiv);
  m.def("scalar_div", ScalarDiv);
  m.def("scalar_power", ScalarPower);

  m.def("ewise_maximum", EwiseMaximum);
  m.def("scalar_maximum", ScalarMaximum);
  m.def("ewise_eq", EwiseEq);
  m.def("scalar_eq", ScalarEq);
  m.def("ewise_ge", EwiseGe);
  m.def("scalar_ge", ScalarGe);

  m.def("ewise_log", EwiseLog);
  m.def("ewise_exp", EwiseExp);
  m.def("ewise_tanh", EwiseTanh);

  m.def("matmul", Matmul);

  m.def("reduce_max", ReduceMax);
  m.def("reduce_sum", ReduceSum);


  // Optimized implementations
  m.def(
      "flash_attention_forward",
      FlashAttentionForward_MatMul,
      py::arg("q"), py::arg("k"), py::arg("v"),
      py::arg("out"), py::arg("lse"),
      py::arg("B"), py::arg("H"), py::arg("N"), py::arg("D"),
      py::arg("causal"),
      py::arg("br") = 32,
      py::arg("bc") = 32,
      py::arg("num_threads") = 128,
      py::arg("pv_vec4") = false);
  m.def(
      "flash_attention_backward",
      FlashAttentionBackward_MatMul,
      py::arg("q"), py::arg("k"), py::arg("v"),
      py::arg("o"), py::arg("lse"), py::arg("dO"),
      py::arg("dq"), py::arg("dk"), py::arg("dv"),
      py::arg("B"), py::arg("H"), py::arg("N"), py::arg("D"),
      py::arg("causal"),
      py::arg("br") = 16,
      py::arg("bc") = 32,
      py::arg("tm") = 4,
      py::arg("tn") = 4,
      py::arg("num_threads") = 128,
      py::arg("use_fma") = true,
      py::arg("auto_select") = true);
}
