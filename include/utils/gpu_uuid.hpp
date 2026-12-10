#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <string>

inline std::string format_cuda_uuid(const cudaUUID_t& uuid) {
  const unsigned char* b =
      reinterpret_cast<const unsigned char*>(uuid.bytes);
  char value[41];
  std::snprintf(value, sizeof(value),
      "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-"
      "%02x%02x%02x%02x%02x%02x",
      b[0],b[1],b[2],b[3],b[4],b[5],b[6],b[7],
      b[8],b[9],b[10],b[11],b[12],b[13],b[14],b[15]);
  return value;
}
