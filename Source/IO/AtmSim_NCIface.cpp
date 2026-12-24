#include <cstdio>

#include "AtmSim_NCIface.H"
#include <AMReX.H>
#include <AMReX_FileSystem.H>
#include <AMReX_Print.H>

#define fatal_abort amrex::Abort

namespace dataset_utils {

namespace {

void check_dataset_status (int ierr)
{
    if (ierr != DATASET_OK) {
        printf("\n%s\n\n", dataset_error_string(ierr));
        fatal_abort("Encountered ArrayFile error; aborting");
    }
}

void check_dataset_file_status (int ierr, const std::string& fname)
{
    if (ierr != DATASET_OK) {
        printf("\n%s\n\n", dataset_error_string(ierr));
        fatal_abort("Encountered ArrayFile error while accessing the file \"" + fname + "\"; aborting");
    }
}

void require_dataset_file (const std::string& fname)
{
    if (!amrex::FileSystem::Exists(fname)) {
        fatal_abort("Could not find the ArrayFile file \"" + fname + "\" -- please check the file names "
                   "given in the inputs file; aborting");
    }
}
}

std::string DatasetDim::name () const
{
    char name_buf[DATASET_MAX_NAME + 1];
    check_dataset_status(dataset_query_dim_name(container_handle, dim_handle, name_buf));
    return std::string(name_buf);
}

size_t DatasetDim::len () const
{
    size_t dlen;
    check_dataset_status(dataset_query_dim_len(container_handle, dim_handle, &dlen));
    return dlen;
}

std::string DatasetVar::name () const
{
    char name_buf[DATASET_MAX_NAME + 1];
    check_dataset_status(dataset_query_var_name(container_handle, var_handle, name_buf));
    return std::string(name_buf);
}

int DatasetVar::ndim () const
{
    int ndims;
    check_dataset_status(dataset_query_var_ndims(container_handle, var_handle, &ndims));
    return ndims;
}

std::vector<std::string> DatasetVar::dim_names () const
{
    int ndims = ndim();
    std::vector<int> dim_handles(ndims);
    std::vector<std::string> vnames(ndims);

    check_dataset_status(dataset_query_var_dim_handles(container_handle, var_handle, dim_handles.data()));

    char buf[DATASET_MAX_NAME + 1];
    for (int i = 0; i < ndims; ++i) {
        check_dataset_status(dataset_query_dim_name(container_handle, dim_handles[i], buf));
        vnames[i] = std::string(buf);
    }

    return vnames;
}

std::vector<size_t> DatasetVar::shape () const
{
    int ndims = ndim();
    std::vector<int> dim_handles(ndims);
    std::vector<size_t> var_shape(ndims);

    for (int i = 0; i < ndims; ++i)
        check_dataset_status(dataset_query_var_dim_handles(container_handle, var_handle, dim_handles.data()));

    for (int i = 0; i < ndims; ++i)
        check_dataset_status(dataset_query_dim_len(container_handle, dim_handles[i], &var_shape[i]));

    return var_shape;
}

void DatasetVar::put (const double* ptr) const
{
    check_dataset_status(dataset_put_var_double(container_handle, var_handle, ptr));
}

void DatasetVar::put (const float* ptr) const
{
    check_dataset_status(dataset_put_var_float(container_handle, var_handle, ptr));
}

void DatasetVar::put (const int* ptr) const
{
    check_dataset_status(nc_put_var_int(container_handle, var_handle, ptr));
}

void DatasetVar::put (const double* dptr,
                 const std::vector<size_t>& start,
                 const std::vector<size_t>& count) const
{
    check_dataset_status(
        dataset_put_block_double(container_handle, var_handle, start.data(), count.data(), dptr));
}

void DatasetVar::put (const double* dptr,
                 const std::vector<size_t>& start,
                 const std::vector<size_t>& count,
                 const std::vector<ptrdiff_t>& stride) const
{
    check_dataset_status(dataset_put_strided_double(
        container_handle, var_handle, start.data(), count.data(), stride.data(), dptr));
}

void DatasetVar::put (const float* dptr,
                 const std::vector<size_t>& start,
                 const std::vector<size_t>& count) const
{
    check_dataset_status(
        dataset_put_block_float(container_handle, var_handle, start.data(), count.data(), dptr));
}

void DatasetVar::put (const float* dptr,
                 const std::vector<size_t>& start,
                 const std::vector<size_t>& count,
                 const std::vector<ptrdiff_t>& stride) const
{
    check_dataset_status(dataset_put_strided_float(
        container_handle, var_handle, start.data(), count.data(), stride.data(), dptr));
}

void DatasetVar::put (const int* dptr,
                 const std::vector<size_t>& start,
                 const std::vector<size_t>& count) const
{
    check_dataset_status(
        nc_put_vara_int(container_handle, var_handle, start.data(), count.data(), dptr));
}

void DatasetVar::put (const int* dptr,
                 const std::vector<size_t>& start,
                 const std::vector<size_t>& count,
                 const std::vector<ptrdiff_t>& stride) const
{
    check_dataset_status(nc_put_vars_int(
        container_handle, var_handle, start.data(), count.data(), stride.data(), dptr));
}

void DatasetVar::put (const char** dptr,
                 const std::vector<size_t>& start,
                 const std::vector<size_t>& count) const
{
    check_dataset_status(
        dataset_put_block_string(container_handle, var_handle, start.data(), count.data(), dptr));
}

void DatasetVar::put (const char** dptr,
                 const std::vector<size_t>& start,
                 const std::vector<size_t>& count,
                 const std::vector<ptrdiff_t>& stride) const
{
    check_dataset_status(dataset_put_strided_string(
        container_handle, var_handle, start.data(), count.data(), stride.data(), dptr));
}

void DatasetVar::get (double* ptr) const
{
    check_dataset_status(dataset_get_var_double(container_handle, var_handle, ptr));
}

void DatasetVar::get (float* ptr) const
{
    check_dataset_status(dataset_get_var_float(container_handle, var_handle, ptr));
}

void DatasetVar::get (int* ptr) const
{
    check_dataset_status(nc_get_var_int(container_handle, var_handle, ptr));
}

void DatasetVar::get (double* dptr,
                 const std::vector<size_t>& start,
                 const std::vector<size_t>& count) const
{
    check_dataset_status(
        dataset_get_block_double(container_handle, var_handle, start.data(), count.data(), dptr));
}

void DatasetVar::get (double* dptr,
                 const std::vector<size_t>& start,
                 const std::vector<size_t>& count,
                 const std::vector<ptrdiff_t>& stride) const
{
    check_dataset_status(dataset_get_strided_double(
        container_handle, var_handle, start.data(), count.data(), stride.data(), dptr));
}

void DatasetVar::get (float* dptr,
                 const std::vector<size_t>& start,
                 const std::vector<size_t>& count) const
{
    check_dataset_status(
        dataset_get_block_float(container_handle, var_handle, start.data(), count.data(), dptr));
}

void DatasetVar::get (float* dptr,
                 const std::vector<size_t>& start,
                 const std::vector<size_t>& count,
                 const std::vector<ptrdiff_t>& stride) const
{
    check_dataset_status(dataset_get_strided_float(
        container_handle, var_handle, start.data(), count.data(), stride.data(), dptr));
}

void DatasetVar::get (int* dptr,
                 const std::vector<size_t>& start,
                 const std::vector<size_t>& count) const
{
    check_dataset_status(
        nc_get_vara_int(container_handle, var_handle, start.data(), count.data(), dptr));
}

void DatasetVar::get (int* dptr,
                 const std::vector<size_t>& start,
                 const std::vector<size_t>& count,
                 const std::vector<ptrdiff_t>& stride) const
{
    check_dataset_status(nc_get_vars_int(
        container_handle, var_handle, start.data(), count.data(), stride.data(), dptr));
}

void DatasetVar::get (char* dptr,
                 const std::vector<size_t>& start,
                 const std::vector<size_t>& count) const
{
    check_dataset_status(
            dataset_get_block_text(container_handle, var_handle, start.data(), count.data(), dptr));
}

void DatasetVar::get (char* dptr,
                 const std::vector<size_t>& start,
                 const std::vector<size_t>& count,
                 const std::vector<ptrdiff_t>& stride) const
{
    check_dataset_status(dataset_get_strided_text(
            container_handle, var_handle, start.data(), count.data(), stride.data(), dptr));
}

bool DatasetVar::has_attribute (const std::string& name) const
{
    int ierr;
    size_t value_len;
    ierr = dataset_query_attribute(container_handle, var_handle, name.data(), nullptr, &value_len);
    return (ierr == DATASET_OK);
}

void DatasetVar::put_attribute (const std::string& name, const std::string& value) const
{
    check_dataset_status(
        dataset_put_attribute_text(container_handle, var_handle, name.data(), value.size(), value.data()));
}

void DatasetVar::put_attribute (const std::string& name, const std::vector<double>& value) const
{
    check_dataset_status(dataset_put_attribute_double(
        container_handle, var_handle, name.data(), DATASET_DOUBLE, value.size(), value.data()));
}

void DatasetVar::put_attribute (const std::string& name, const std::vector<float>& value) const
{
    check_dataset_status(dataset_put_attribute_float(
        container_handle, var_handle, name.data(), DATASET_FLOAT, value.size(), value.data()));
}

void DatasetVar::put_attribute (const std::string& name, const std::vector<int>& value) const
{
    check_dataset_status(nc_put_att_int(
        container_handle, var_handle, name.data(), DATASET_INT, value.size(), value.data()));
}

std::string DatasetVar::get_attribute (const std::string& name) const
{
    size_t value_len;
    std::vector<char> attr_buffer;
    check_dataset_status(dataset_query_attribute_len(container_handle, var_handle, name.data(), &value_len));
    attr_buffer.resize(value_len);
    check_dataset_status(dataset_get_attribute_text(container_handle, var_handle, name.data(), attr_buffer.data()));
    return std::string{attr_buffer.begin(), attr_buffer.end()};
}

void DatasetVar::get_attribute (const std::string& name, std::vector<double>& values) const
{
    size_t value_len;
    check_dataset_status(dataset_query_attribute_len(container_handle, var_handle, name.data(), &value_len));
    values.resize(value_len);
    check_dataset_status(dataset_get_attribute_double(container_handle, var_handle, name.data(), values.data()));
}

void DatasetVar::get_attribute (const std::string& name, std::vector<float>& values) const
{
    size_t value_len;
    check_dataset_status(dataset_query_attribute_len(container_handle, var_handle, name.data(), &value_len));
    values.resize(value_len);
    check_dataset_status(dataset_get_attribute_float(container_handle, var_handle, name.data(), values.data()));
}

void DatasetVar::get_attribute (const std::string& name, std::vector<int>& values) const
{
    size_t value_len;
    check_dataset_status(dataset_query_attribute_len(container_handle, var_handle, name.data(), &value_len));
    values.resize(value_len);
    check_dataset_status(nc_get_att_int(container_handle, var_handle, name.data(), values.data()));
}

void DatasetVar::parallel_access (const int access_mode) const
{
    if (amrex::ParallelContext::NProcsAll() == 1) return;
    check_dataset_status(dataset_var_parallel_access(container_handle, var_handle, access_mode));
}

std::string DatasetGroup::name () const
{
    size_t nlen;
    std::vector<char> group_name_buf;
    check_dataset_status(dataset_query_group_name_len(container_handle, &nlen));
    group_name_buf.resize(nlen + 1);
    check_dataset_status(dataset_query_group_name(container_handle, group_name_buf.data()));
    return std::string(group_name_buf.data(), nlen);
}

std::string DatasetGroup::full_name () const
{
    size_t nlen;
    std::vector<char> group_name_buf;
    check_dataset_status(dataset_query_group_name_full(container_handle, &nlen, nullptr));
    group_name_buf.resize(nlen + 1);
    check_dataset_status(dataset_query_group_name_full(container_handle, &nlen, group_name_buf.data()));
    return std::string(group_name_buf.data(), nlen);
}

DatasetGroup DatasetGroup::group (const std::string& name) const
{
    int newid;
    check_dataset_status(dataset_query_group_handle(container_handle, name.data(), &newid));
    return DatasetGroup(newid, this);
}

DatasetDim DatasetGroup::dim (const std::string& name) const
{
    int newid;
    check_dataset_status(dataset_query_dim_handle(container_handle, name.data(), &newid));
    return DatasetDim{container_handle, newid};
}

void DatasetGroup::declare_dim (const std::string& name, const size_t len) const
{
    int newid;
    check_dataset_status(dataset_declare_dim(container_handle, name.data(), len, &newid));
}

void DatasetGroup::declare_array (const std::string& name,
                         const dataset_type dtype,
                         const std::vector<std::string>& dim_labels) const
{
    int newid;
    int ndims = dim_labels.size();
    std::vector<int> dim_handles(ndims);
    for (int i = 0; i < ndims; ++i) dim_handles[i] = dim(dim_labels[i]).dim_handle;

    check_dataset_status(
        dataset_declare_var(container_handle, name.data(), dtype, ndims, dim_handles.data(), &newid));
}

DatasetVar DatasetGroup::var (const std::string& name) const
{
    int var_handle;
    check_dataset_status(dataset_query_var_handle(container_handle, name.data(), &var_handle));
    return DatasetVar{container_handle, var_handle};
}

int DatasetGroup::count_groups () const
{
    int n_subgroups;
    check_dataset_status(dataset_query_groups(container_handle, &n_subgroups, nullptr));
    return n_subgroups;
}

int DatasetGroup::count_dimensions () const
{
    int ndims;
    check_dataset_status(dataset_query(container_handle, &ndims, nullptr, nullptr, nullptr));
    return ndims;
}

int DatasetGroup::count_attributes () const
{
    int attr_count;
    check_dataset_status(dataset_query(container_handle, nullptr, nullptr, &attr_count, nullptr));
    return attr_count;
}

int DatasetGroup::count_variables () const
{
    int nvars;
    check_dataset_status(dataset_query(container_handle, nullptr, &nvars, nullptr, nullptr));
    return nvars;
}

bool DatasetGroup::contains_group (const std::string& name) const
{
    int id;
    int ierr = dataset_query_group_handle(container_handle, name.data(), &id);
    return (ierr == DATASET_OK);
}

bool DatasetGroup::contains_dim (const std::string& name) const
{
    int id;
    int ierr = dataset_query_dim_handle(container_handle, name.data(), &id);
    return (ierr == DATASET_OK);
}

int DatasetGroup::get_id (const std::string& name) const
{
    int lookup_handle = 0;
    int ierr = dataset_query_var_handle (container_handle, name.data(), &lookup_handle);
    if (ierr == DATASET_ERR_NO_VAR) {
        amrex::Abort("ArrayFile variable '" + name + "' does not exist");
    }
    return lookup_handle;
}

bool DatasetGroup::contains_var (const std::string& name) const
{
    int probe_handle = 0;
    int ierr = dataset_query_var_handle(container_handle, name.data(), &probe_handle);
    return (ierr  == DATASET_OK);
}

bool DatasetGroup::has_attribute (const std::string& name) const
{
    int ierr;
    size_t value_len;
    ierr = dataset_query_attribute(container_handle, DATASET_GLOBAL_SCOPE, name.data(), nullptr, &value_len);
    return (ierr == DATASET_OK);
}

void DatasetGroup::put_attribute (const std::string& name, const std::string& value) const
{
    check_dataset_status(dataset_put_attribute_text(
        container_handle, DATASET_GLOBAL_SCOPE, name.data(), value.size(), value.data()));
}

void DatasetGroup::put_attribute (const std::string& name, const std::vector<double>& value) const
{
    check_dataset_status(dataset_put_attribute_double(
        container_handle, DATASET_GLOBAL_SCOPE, name.data(), DATASET_DOUBLE, value.size(), value.data()));
}

void DatasetGroup::put_attribute (const std::string& name, const std::vector<float>& value) const
{
    check_dataset_status(dataset_put_attribute_float(
        container_handle, DATASET_GLOBAL_SCOPE, name.data(), DATASET_FLOAT, value.size(), value.data()));
}

void DatasetGroup::put_attribute (const std::string& name, const std::vector<int>& value) const
{
    check_dataset_status(nc_put_att_int(
        container_handle, DATASET_GLOBAL_SCOPE, name.data(), DATASET_INT, value.size(), value.data()));
}

std::string DatasetGroup::get_attribute (const std::string& name) const
{
    size_t value_len;
    std::vector<char> attr_buffer;
    check_dataset_status(dataset_query_attribute_len(container_handle, DATASET_GLOBAL_SCOPE, name.data(), &value_len));
    attr_buffer.resize(value_len);
    check_dataset_status(dataset_get_attribute_text(container_handle, DATASET_GLOBAL_SCOPE, name.data(), attr_buffer.data()));
    return std::string{attr_buffer.begin(), attr_buffer.end()};
}

void DatasetGroup::get_attribute (const std::string& name, std::vector<double>& values) const
{
    size_t value_len;
    check_dataset_status(dataset_query_attribute_len(container_handle, DATASET_GLOBAL_SCOPE, name.data(), &value_len));
    values.resize(value_len);
    check_dataset_status(
        dataset_get_attribute_double(container_handle, DATASET_GLOBAL_SCOPE, name.data(), values.data()));
}

void DatasetGroup::get_attribute (const std::string& name, std::vector<float>& values) const
{
    size_t value_len;
    check_dataset_status(dataset_query_attribute_len(container_handle, DATASET_GLOBAL_SCOPE, name.data(), &value_len));
    values.resize(value_len);
    check_dataset_status(
        dataset_get_attribute_float(container_handle, DATASET_GLOBAL_SCOPE, name.data(), values.data()));
}

void DatasetGroup::get_attribute (const std::string& name, std::vector<int>& values) const
{
    size_t value_len;
    check_dataset_status(dataset_query_attribute_len(container_handle, DATASET_GLOBAL_SCOPE, name.data(), &value_len));
    values.resize(value_len);
    check_dataset_status(nc_get_att_int(container_handle, DATASET_GLOBAL_SCOPE, name.data(), values.data()));
}

std::vector<DatasetGroup> DatasetGroup::list_groups () const
{
    std::vector<DatasetGroup> group_list;
    int n_subgroups = count_groups();

    if (n_subgroups < 1) return group_list;

    std::vector<int> group_handles(n_subgroups);
    check_dataset_status(dataset_query_groups(container_handle, &n_subgroups, group_handles.data()));
    group_list.reserve(n_subgroups);
    for (int i = 0; i < n_subgroups; ++i) group_list.emplace_back(DatasetGroup(group_handles[i], this));
    return group_list;
}

std::vector<DatasetDim> DatasetGroup::list_dims () const
{
    std::vector<DatasetDim> dim_list;
    int ndims = count_dimensions();
    if (ndims < 1) return dim_list;

    std::vector<int> dim_handles(ndims);
    check_dataset_status(dataset_query_dim_handles(container_handle, &ndims, dim_handles.data(), 0));
    dim_list.reserve(ndims);
    for (int i = 0; i < ndims; ++i) {
        dim_list.emplace_back(DatasetDim{container_handle, dim_handles[i]});
    }
    return dim_list;
}

std::vector<DatasetVar> DatasetGroup::list_vars () const
{
    std::vector<DatasetVar> var_list;
    int nvars = count_variables();
    var_list.reserve(nvars);
    for (int i = 0; i < nvars; ++i) {
        var_list.emplace_back(DatasetVar{container_handle, i});
    }
    return var_list;
}

void DatasetGroup::enter_define_mode () const
{
    int ierr;
    ierr = dataset_reenter_define(container_handle);

    if (ierr == DATASET_ERR_IN_DEFINE) return;
    check_dataset_status(ierr);
}

void DatasetGroup::exit_define_mode () const { check_dataset_status(dataset_end_define(container_handle)); }

DatasetFile DatasetFile::create (const std::string& name, const int access_mode)
{
    int container_handle;
    check_dataset_file_status(dataset_create(name.data(), access_mode, &container_handle), name);
    return DatasetFile(container_handle);
}

DatasetFile DatasetFile::open (const std::string& name, const int access_mode)
{
    int container_handle;
    require_dataset_file(name);
    check_dataset_file_status(dataset_open(name.data(), access_mode, &container_handle), name);
    return DatasetFile(container_handle);
}

DatasetFile DatasetFile::create_parallel (const std::string& name, const int access_mode, MPI_Comm comm, MPI_Info info)
{
    int container_handle;
    if (amrex::ParallelContext::NProcsAll() > 1) {
        check_dataset_file_status(dataset_create_parallel(name.data(), access_mode, comm, info, &container_handle), name);
    } else {
        check_dataset_file_status(dataset_create(name.data(), access_mode, &container_handle), name);
    }
    return DatasetFile(container_handle);
}

DatasetFile DatasetFile::open_parallel (const std::string& name, const int access_mode, MPI_Comm comm, MPI_Info info)
{
    int container_handle;
    require_dataset_file(name);
    if (amrex::ParallelContext::NProcsAll() > 1) {
        check_dataset_file_status(dataset_open_parallel(name.data(), access_mode, comm, info, &container_handle), name);
    } else {
        check_dataset_file_status(dataset_open(name.data(), access_mode, &container_handle), name);
    }
    return DatasetFile(container_handle);
}

DatasetFile::~DatasetFile ()
{
    if (is_open) check_dataset_status(dataset_close(container_handle));
}

void DatasetFile::close ()
{
    is_open = false;
    check_dataset_status(dataset_close(container_handle));
}
}
