"""Read-only Linux Vulkan probe. Usage: python isaac_probe04.py [/path/to/libvulkan.so.1]

The loader reads VK_ICD_FILENAMES and VK_DRIVER_FILES from the caller. Only a
VkInstance is created. This does not test logical device creation or rendering.
"""
import ctypes as C
import json
import os
import sys
import uuid


U, P, S = C.c_uint32, C.c_void_p, C.c_char_p
Result = C.c_int32
V11, V12 = (1 << 22) | (1 << 12), (1 << 22) | (2 << 12)
HEADER = [("sType", U), ("pNext", P)]


class AppInfo(C.Structure):
    _fields_ = HEADER + [("app", S), ("version", U), ("engine", S),
                         ("engineVersion", U), ("apiVersion", U)]


class InstanceInfo(C.Structure):
    _fields_ = HEADER + [("flags", U), ("app", C.POINTER(AppInfo)),
                         ("layerCount", U), ("layers", C.POINTER(S)),
                         ("extensionCount", U), ("extensions", C.POINTER(S))]


class Extension(C.Structure):
    _fields_ = [("name", C.c_char * 256), ("specVersion", U)]


class Properties(C.Structure):
    # Only decode VkPhysicalDeviceProperties' fixed prefix. The output buffer
    # includes aligned space for pipelineCacheUUID, limits and sparseProperties.
    _fields_ = [("apiVersion", U), ("driverVersion", U), ("vendorID", U),
                ("deviceID", U), ("deviceType", U), ("name", C.c_char * 256),
                ("reserved", C.c_uint64 * 512)]


class Properties2(C.Structure):
    _fields_ = HEADER + [("properties", Properties)]


class DeviceID(C.Structure):
    _fields_ = HEADER + [("deviceUUID", C.c_ubyte * 16), ("driverUUID", C.c_ubyte * 16),
                         ("luid", C.c_ubyte * 8), ("mask", U), ("valid", U)]


class PCI(C.Structure):
    _fields_ = HEADER + [("domain", U), ("bus", U), ("device", U), ("function", U)]


class FeatureOutput(C.Structure):
    # Each queried feature structure starts with sType, pNext and VkBool32s.
    # The largest here is VkPhysicalDeviceFeatures2 (55 VkBool32s).
    _fields_ = HEADER + [("flags", U * 55)]


RT = {
    "VK_KHR_acceleration_structure": (1000150013, "accelerationStructure"),
    "VK_KHR_ray_tracing_pipeline": (1000347000, "rayTracingPipeline"),
    "VK_KHR_ray_query": (1000348013, "rayQuery"),
}
CHECK = list(RT) + [
    "VK_KHR_deferred_host_operations", "VK_KHR_buffer_device_address",
    "VK_EXT_descriptor_indexing", "VK_KHR_spirv_1_4", "VK_KHR_shader_float_controls",
    "VK_KHR_external_memory", "VK_KHR_external_memory_fd", "VK_KHR_external_semaphore",
    "VK_KHR_external_semaphore_fd", "VK_KHR_timeline_semaphore", "VK_KHR_swapchain",
    "VK_EXT_pci_bus_info", "VK_NV_ray_tracing",
]


def version(v):
    return f"{(v >> 22) & 127}.{(v >> 12) & 1023}.{v & 4095}"


def bind(lib, name, result, *args):
    f = getattr(lib, name)
    f.restype, f.argtypes = result, args
    return f


def check(f, rc):
    if rc:
        name = {-1: "OUT_OF_HOST_MEMORY", -2: "OUT_OF_DEVICE_MEMORY",
                -3: "INITIALIZATION_FAILED", -4: "DEVICE_LOST", -6: "LAYER_NOT_PRESENT",
                -7: "EXTENSION_NOT_PRESENT", -9: "INCOMPATIBLE_DRIVER",
                -13: "UNKNOWN"}.get(rc)
        raise RuntimeError(f"{f.__name__}: VkResult {rc}" + (f" VK_ERROR_{name}" if name else ""))


def enumerate_vk(f, element, *args):
    count = U()
    for _ in range(4):
        check(f, f(*args, C.byref(count), None))
        if not count.value:
            return []
        items = (element * count.value)()
        rc = f(*args, C.byref(count), items)
        if rc != 5:  # VK_INCOMPLETE: the count may change between calls
            check(f, rc)
            return items[:count.value]
    raise RuntimeError(f"{f.__name__}: repeated VK_INCOMPLETE")


def details(lib, handle, api, row):
    prop = Properties()
    bind(lib, "vkGetPhysicalDeviceProperties", None, P, C.POINTER(Properties))(
        handle, C.byref(prop))
    v = prop.driverVersion
    row.update(name=prop.name.decode(errors="replace"), api_version=version(prop.apiVersion),
               vendor_id=hex(prop.vendorID), device_id=hex(prop.deviceID), device_type=prop.deviceType,
               driver_version_raw=v)
    if prop.vendorID == 0x10DE:
        row["nvidia_driver_version"] = f"{v >> 22}.{(v >> 14) & 255:02}.{(v >> 6) & 255:02}.{v & 63}"
    enum = bind(lib, "vkEnumerateDeviceExtensionProperties", Result, P, S,
                C.POINTER(U), C.POINTER(Extension))
    names = {x.name.decode() for x in enumerate_vk(enum, Extension, handle, None)}
    row["extension_count"] = len(names)
    row["advertised_extensions"] = {name: name in names for name in CHECK}
    if min(api, prop.apiVersion) < V11:
        row["feature_query"] = "requires Vulkan 1.1"
        return

    pci = PCI(sType=1000212000)
    ids = DeviceID(sType=1000071004)
    if "VK_EXT_pci_bus_info" in names:
        ids.pNext = C.addressof(pci)
    more = Properties2(sType=1000059001, pNext=C.addressof(ids))
    bind(lib, "vkGetPhysicalDeviceProperties2", None, P, C.POINTER(Properties2))(
        handle, C.byref(more))
    row["device_uuid"] = str(uuid.UUID(bytes=bytes(ids.deviceUUID)))
    if ids.pNext:
        row["pci_bus_id"] = f"{pci.domain:04x}:{pci.bus:02x}:{pci.device:02x}.{pci.function}"

    features = FeatureOutput(sType=1000059000)
    nodes = {}
    for ext, (stype, field) in RT.items():
        if ext in names:
            nodes[field] = FeatureOutput(sType=stype, pNext=features.pNext)
            features.pNext = C.addressof(nodes[field])
    bind(lib, "vkGetPhysicalDeviceFeatures2", None, P, C.POINTER(FeatureOutput))(
        handle, C.byref(features))
    row["ray_tracing_features"] = {field: bool(nodes[field].flags[0]) if field in nodes else False
                                   for _, field in RT.values()}


def probe(out):
    lib = C.CDLL(out["library"])
    loader = U(1 << 22)  # Vulkan 1.0 loaders lack vkEnumerateInstanceVersion.
    if hasattr(lib, "vkEnumerateInstanceVersion"):
        get_version = bind(lib, "vkEnumerateInstanceVersion", Result, C.POINTER(U))
        check(get_version, get_version(C.byref(loader)))
    api = min(V12, loader.value)
    out.update(loader_api_version=version(loader.value), instance_api_version=version(api))
    app = AppInfo(sType=0, app=b"isaac_probe04", apiVersion=api)
    info = InstanceInfo(sType=1, app=C.pointer(app))
    instance = P()
    create = bind(lib, "vkCreateInstance", Result, C.POINTER(InstanceInfo), P, C.POINTER(P))
    destroy = bind(lib, "vkDestroyInstance", None, P, P)
    check(create, create(C.byref(info), None, C.byref(instance)))
    try:
        enum = bind(lib, "vkEnumeratePhysicalDevices", Result, P, C.POINTER(U), C.POINTER(P))
        devices = enumerate_vk(enum, P, instance)
        if not devices:
            out["errors"].append("vkEnumeratePhysicalDevices: no devices")
        for i, handle in enumerate(devices):
            row = {"vulkan_index": i}
            out["devices"].append(row)
            try:
                details(lib, handle, api, row)
            except Exception as exc:
                out["errors"].append(f"device {i}: {exc}")
    finally:
        destroy(instance, None)


def main():
    out = {"library": sys.argv[1] if len(sys.argv) > 1 else "libvulkan.so.1",
           "VK_ICD_FILENAMES": os.getenv("VK_ICD_FILENAMES"),
           "VK_DRIVER_FILES": os.getenv("VK_DRIVER_FILES"), "devices": [], "errors": []}
    try:
        probe(out)
    except Exception as exc:
        out["errors"].append(str(exc))
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return int(bool(out["errors"]))


if __name__ == "__main__":
    sys.exit(main())
