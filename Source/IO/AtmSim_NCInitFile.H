#ifndef ATMSIM_NC_INPUT_READER_H_
#define ATMSIM_NC_INPUT_READER_H_

#include <sstream>
#include <string>
#include <atomic>
#include <cfenv>

#include "AMReX_FArrayBox.H"
#include "AMReX_IArrayBox.H"
#include "AtmSim_EpochTime.H"
#include "AtmSim_NCIface.H"

using PlaneList = amrex::Vector<amrex::FArrayBox>;

enum class NC_Field_Layout {
    Frame_Soil_Y_X,
    Frame_Vert_Y_X,
    Frame_Y_X,
    Frame_Vert,
    Frame_Soil,
    Time,
    Frame_BdyWidth_Vert_Y,
    Frame_BdyWidth_Vert_X,
    Frame_BdyWidth_Y,
    Frame_BdyWidth_X
};

template <typename DataType>
struct NDBuffer
{
   using ElemType = typename std::remove_const<DataType>::type;

   explicit NDBuffer (const std::string vname, const std::vector<size_t>& var_shape)
                    : name{vname}, shape{var_shape},
                      data{std::shared_ptr<ElemType[]>(new ElemType[this->ndim()],
                                                   std::default_delete<ElemType[]>())} {}

   NDBuffer () : name{"null"}, data{nullptr} {}

   decltype(auto) get_data () {
     return data.get();
   }

   std::string get_array_name () {
     return name;
   }

   std::vector<size_t> get_extents () {
     return shape;
   }

   size_t ndim () {
     size_t num = 1;
     int isize = static_cast<int>(shape.size());
     for (auto i=0; i<isize; ++i) num *= shape[i];
     return num;
   }

   void set_extents (std::vector<size_t> var_shape) {
     shape = var_shape;
    }

 private:
   std::string name;
   std::vector<size_t> shape;
   std::shared_ptr<ElemType[]> data;
};

int AssembleFABsFromMesobdyFile (const std::string &fname,
                             amrex::Vector<amrex::Vector<amrex::FArrayBox>>& face_data_xlo,
                             amrex::Vector<amrex::Vector<amrex::FArrayBox>>& face_data_xhi,
                             amrex::Vector<amrex::Vector<amrex::FArrayBox>>& face_data_ylo,
                             amrex::Vector<amrex::Vector<amrex::FArrayBox>>& face_data_yhi);

template<typename ElemType>
void LoadNcFrame (const std::string& fname,
                                  const int frame_index,
                                  amrex::Vector<std::string> names,
                                  amrex::Vector<NDBuffer<ElemType> >& arrays,
                                  amrex::Vector<int>& success)
{
    amrex::Print() << "Reading time slice " << frame_index << " from " << fname << std::endl;
    AMREX_ASSERT(arrays.size() == names.size());

    if (amrex::ParallelDescriptor::IOProcessor())
    {
        auto ncf = dataset_utils::DatasetFile::open(fname, NC_OVERWRITE_FLAG | NC_HDF5_FORMAT);

        int ntimes = ncf.dim("Time").len();
        AMREX_ALWAYS_ASSERT((frame_index >= 0) && (frame_index < ntimes));

        for (auto n=0; n<arrays.size(); ++n)
        {
            std::string output_field_name = names[n];
            std::string file_field_name  = names[n];
            if (file_field_name.substr(0,2) == "R_") {
                file_field_name  = names[n+4];
            }

            success[n] = ncf.contains_var(file_field_name);

            if (success[n] == 1)
            {
                std::vector<std::string> dim_names = ncf.var(file_field_name).dim_names();
                AMREX_ALWAYS_ASSERT(dim_names[0] == "Time");

                std::vector<size_t> count = ncf.var(file_field_name).shape();
                std::vector<size_t> start(count.size(), 0);
                start[0] = frame_index;
                count[0] = 1;

                arrays[n] = NDBuffer<ElemType>(file_field_name, count);
                ElemType* dataPtr = arrays[n].get_data();

                ncf.var(file_field_name).get(dataPtr, start, count);
            }
        }
        ncf.close();
    }
}

template<typename ElemType>
void LoadNcArrays (const std::string& fname, amrex::Vector<std::string> names,
                     amrex::Vector<NDBuffer<ElemType> >& arrays, amrex::Vector<int>& success)
{
    AMREX_ASSERT(arrays.size() == names.size());

    if (amrex::ParallelDescriptor::IOProcessor())
    {
        auto saved_fp_exceptions = amrex::disableFPExcept(amrex::FPExcept::all);

        auto ncf = dataset_utils::DatasetFile::open(fname, NC_OVERWRITE_FLAG | NC_HDF5_FORMAT);



        for (auto n=0; n<arrays.size(); ++n)
        {
            std::string output_field_name = names[n];
            std::string file_field_name  = names[n];

            if (file_field_name.substr(0,2) == "R_") {
                file_field_name  = names[n+4];
            }

            success[n] = ncf.contains_var(file_field_name);
            if (success[n] == 0) {
                amrex::Print() << " Skipping " << file_field_name << std::endl;
            } else {
                amrex::Print() << " Reading  " << file_field_name << std::endl;
            }

            if (success[n] == 1) {

                std::vector<std::string> dim_names = ncf.var(file_field_name).dim_names();
                AMREX_ALWAYS_ASSERT(dim_names[0] == "Time" || dim_names[0] == "time");

                std::vector<size_t> shape = ncf.var(file_field_name).shape();
                arrays[n]                 = NDBuffer<ElemType>(file_field_name,shape);
                ElemType* dataPtr            = arrays[n].get_data();

                std::vector<size_t> start(shape.size(), 0);


                ncf.var(file_field_name).get(dataPtr, start, shape);

            }
        }
        ncf.close();

        std::feclearexcept(FE_ALL_EXCEPT);
        amrex::setFPExcept(saved_fp_exceptions);
    }
}

template<class FAB,typename ElemType>
void
copy_arrays_into_fab (int iv,
                      const amrex::Box& domain,
                      amrex::Vector<NDBuffer<float>>& loaded_arrays,
                      const std::string& var_name,
                      NC_Field_Layout& layout_kind,
                      FAB& temp)
{
    int ns1 = 0, ns2 = 0, ns3 = 0;
    if (layout_kind == NC_Field_Layout::Frame_Vert) {
        ns1 = loaded_arrays[iv].get_extents()[1];
        ns2 = 1;
        ns3 = 1;
    } else if (layout_kind == NC_Field_Layout::Frame_Y_X) {
        ns1 = 1;
        ns2 = loaded_arrays[iv].get_extents()[1];
        ns3 = loaded_arrays[iv].get_extents()[2];
    } else if (layout_kind == NC_Field_Layout::Frame_Vert_Y_X) {
        ns1 = loaded_arrays[iv].get_extents()[1];
        ns2 = loaded_arrays[iv].get_extents()[2];
        ns3 = loaded_arrays[iv].get_extents()[3];
    } else if (layout_kind == NC_Field_Layout::Frame_Soil_Y_X) {
        ns1 = loaded_arrays[iv].get_extents()[1];
        ns2 = loaded_arrays[iv].get_extents()[2];
        ns3 = loaded_arrays[iv].get_extents()[3];
    } else if (layout_kind == NC_Field_Layout::Frame_Soil) {
        ns1 = loaded_arrays[iv].get_extents()[1];
        ns2 = 1;
        ns3 = 1;
    }
    else {
        amrex::Abort("copy_arrays_into_fab: variable " + var_name +
                     " has NC_Field_Layout " + std::to_string(static_cast<int>(layout_kind)) +
                     ", which this reader does not handle (only Frame_Vert, Frame_Y_X,"
                     " Frame_Vert_Y_X, Frame_Soil_Y_X and Frame_Soil)");
    }

    int khi = std::min(domain.bigEnd(2), ns1-1);

    amrex::Box in_box(amrex::IntVect(0,0,0), amrex::IntVect(ns3-1,ns2-1,ns1-1));
    amrex::Box staggered_index_box(amrex::IntVect(0,0,0), amrex::IntVect(ns3-1,ns2-1,khi));

    if (var_name == "PH" || var_name == "PHB" || var_name == "C1F" || var_name == "C2F") {
        staggered_index_box.setType(amrex::IndexType(amrex::IntVect(0,0,1)));
        staggered_index_box.setBig(2, khi+1);
    }
    else if (var_name == "U" || var_name == "UU" || var_name == "MAPFAC_U") {
        staggered_index_box.setType(amrex::IndexType(amrex::IntVect(1,0,0)));
    }
    else if (var_name == "V" || var_name == "VV" || var_name == "MAPFAC_V") {
        staggered_index_box.setType(amrex::IndexType(amrex::IntVect(0,1,0)));
    }
    else if (var_name == "W" || var_name == "WW") {
        staggered_index_box.setType(amrex::IndexType(amrex::IntVect(0,0,1)));
        staggered_index_box.setBig(2, khi+1);
    }
    else if (var_name == "SOIL_TEMP" || var_name == "SOIL_MOIST" || var_name == "SH2O" || var_name == "ZS" || var_name == "DZS") {
        staggered_index_box.setType(amrex::IndexType(amrex::IntVect(0,0,1)));
    }

    amrex::Arena* Chosen_Arena = amrex::The_Arena();
#ifdef AMREX_USE_GPU
    Chosen_Arena = amrex::The_Pinned_Arena();
#endif
    temp.resize(staggered_index_box,1, Chosen_Arena);
    amrex::Array4<ElemType> patch_arr = temp.array();

    int ioff = temp.box().smallEnd()[0];
    int joff = temp.box().smallEnd()[1];
    int kmax = temp.box().bigEnd()[2];

    auto num_pts = in_box.numPts();

    for (int n(0); n < num_pts; ++n) {
        int k  = n / (ns2*ns3);
        if (k > kmax) continue;
        int j  = (n - k*(ns2*ns3)) / ns3 + joff;
        int i  = n - k*(ns2*ns3) - (j-joff) * ns3 + ioff;
        patch_arr(i,j,k,0) = static_cast<ElemType>(*(loaded_arrays[iv].get_data()+n));
    }
}

template<class FAB,typename ElemType>
void
AssembleFABsFromNcFile (const amrex::Box& domain,
                         const std::string &fname,
                         amrex::Vector<std::string> requested_var_names,
                         amrex::Vector<enum NC_Field_Layout> layout_kinds,
                         amrex::Vector<FAB*> target_fabs,
                         amrex::Vector<int>& success,
                         bool retain_on_host = false)
{
    int ioproc = amrex::ParallelDescriptor::IOProcessorNumber();

    amrex::Vector<NDBuffer<float>> loaded_arrays(requested_var_names.size());

    if (amrex::ParallelDescriptor::IOProcessor())
    {
        LoadNcArrays(fname, requested_var_names, loaded_arrays, success);
    }

    amrex::ParallelDescriptor::Bcast(success.dataPtr(), success.size(), ioproc);

    for (int iv = 0; iv < requested_var_names.size(); iv++)
    {
        if (success[iv] == 1) {
            FAB tmp;
            if (amrex::ParallelDescriptor::IOProcessor()) {
                copy_arrays_into_fab<FAB,ElemType>(iv, domain, loaded_arrays, requested_var_names[iv], layout_kinds[iv], tmp);
            }

            int ncomp = tmp.nComp();
            amrex::Box box = tmp.box();

            amrex::ParallelDescriptor::Bcast(&box,   1, ioproc);
            amrex::ParallelDescriptor::Bcast(&ncomp, 1, ioproc);

            if (!amrex::ParallelDescriptor::IOProcessor()) {
#ifdef AMREX_USE_GPU
                tmp.resize(box,ncomp,amrex::The_Pinned_Arena());
#else
                tmp.resize(box,ncomp);
#endif
            }

            amrex::ParallelDescriptor::Bcast(tmp.dataPtr(), tmp.size(), ioproc);

            amrex::Box  fab_region = tmp.box();
            amrex::Dim3 domain_lo_idx = lbound(domain);
            fab_region += amrex::IntVect(domain_lo_idx.x,domain_lo_idx.y,domain_lo_idx.z);
            if (retain_on_host) {
                *target_fabs[iv] = std::move(tmp);
                target_fabs[iv]->shift(amrex::IntVect(domain_lo_idx.x,domain_lo_idx.y,domain_lo_idx.z));
                continue;
            }
            target_fabs[iv]->resize(fab_region,1);
#ifdef AMREX_USE_GPU
            amrex::Gpu::copy(amrex::Gpu::hostToDevice,
                             tmp.dataPtr(), tmp.dataPtr() + tmp.size(),
                             target_fabs[iv]->dataPtr());
#else
            target_fabs[iv]->copy(tmp,tmp.box(),0,fab_region,0,1);
#endif
        }
    }
}
#endif
