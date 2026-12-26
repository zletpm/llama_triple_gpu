// Minimal stand-in for NVIDIA's nvml.h (our CUDA folder has none). Only what ggml-cuda.cu uses to tell workstation cards from GeForce;
// the functions themselves are loaded at run time from the driver's nvml.dll. Values as in NVIDIA's NVML API reference.
#pragma once
typedef enum { NVML_SUCCESS = 0 } nvmlReturn_t;
typedef struct nvmlDevice_st * nvmlDevice_t;
typedef enum { NVML_BRAND_UNKNOWN = 0, NVML_BRAND_QUADRO = 1, NVML_BRAND_QUADRO_RTX = 12, NVML_BRAND_NVIDIA_RTX = 13 } nvmlBrandType_t;
#ifdef __cplusplus
extern "C" {
#endif
nvmlReturn_t nvmlInit_v2(void);
nvmlReturn_t nvmlShutdown(void);
nvmlReturn_t nvmlDeviceGetHandleByPciBusId_v2(const char * pciBusId, nvmlDevice_t * device);
nvmlReturn_t nvmlDeviceGetBrand(nvmlDevice_t device, nvmlBrandType_t * type);
#ifdef __cplusplus
}
#endif
