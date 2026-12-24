
#ifndef ATMSIM_DATASET_IFACE_H
#define ATMSIM_DATASET_IFACE_H


namespace dataset_utils {

struct DatasetDim
{
    const int container_handle{-1};
    const int dim_handle{-1};
};

struct DatasetVar
{
    const int container_handle{-1};
    const int var_handle{-1};
};

class DatasetGroup
{
public:
    const int container_handle{-1};
};

class DatasetFile : public DatasetGroup
{};

}


#endif
