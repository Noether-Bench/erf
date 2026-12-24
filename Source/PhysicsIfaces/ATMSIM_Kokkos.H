#ifndef ATMSIM_KOKKOS_H
#define ATMSIM_KOKKOS_H
using KokkosSerialHost    = KokkosApi::Device<KokkosApi::Serial, KokkosApi::HostMemory>;
#if defined(ATMSIM_USE_CUDA)
using KokkosActiveDevice = KokkosApi::Device<KokkosApi::Cuda, KokkosApi::CudaDeviceMemory>;
#elif defined(ATMSIM_USE_HIP)
using KokkosActiveDevice = KokkosApi::Device<KokkosApi::HIP, KokkosApi::HipDeviceMemory>;
#elif defined(ATMSIM_USE_SYCL)
using KokkosActiveDevice = KokkosApi::Device<KokkosApi::Experimental::SYCL, KokkosApi::Experimental::SyclUnifiedMemory>;
#else
using KokkosActiveDevice = KokkosSerialHost;
#endif
using ScalarT            = amrex::Real;
using array_layout         = KokkosApi::RowMajorOrder;
using KokkosActiveMemory = KokkosApi::ActiveExecSpace::memory_region;
using scalarHost1d_k     = KokkosApi::View<ScalarT* , KokkosSerialHost>;
using scalarHost2d_k     = KokkosApi::View<ScalarT**, array_layout, KokkosSerialHost>;
using scalar1d_k         = KokkosApi::View<ScalarT*  , KokkosActiveDevice>;
using scalar2d_k         = KokkosApi::View<ScalarT** , array_layout, KokkosActiveDevice>;
using scalar3d_k         = KokkosApi::View<ScalarT***, array_layout, KokkosActiveDevice>;
using integer1d_k          = KokkosApi::View<int*  , KokkosActiveDevice>;
using integer2d_k          = KokkosApi::View<int** , array_layout, KokkosActiveDevice>;
using integer3d_k          = KokkosApi::View<int***, array_layout, KokkosActiveDevice>;
#endif
