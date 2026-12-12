import xml.etree.ElementTree as ET
def read_overview(path):
    root = ET.parse(path).getroot()
    def number(field):
        node = root.find(field)
        if node is None or node.text is None:
            raise ValueError(f"Missing {field} in {path}")
        return float(node.text)
    return {
        "fft_size": int(number("search_parameters/size")),
        "dm": number("dedispersion_trials/trial"),
        "frequency_min_hz": number("search_parameters/min_freq"),
        "frequency_max_hz": number("search_parameters/max_freq"),
        "n_harmonic_levels": int(number("search_parameters/nharmonics")),
        "search_seconds": number("execution_times/searching"),
        "peasoup_total_seconds": number("execution_times/total"),
        "dedispersion_seconds": number("execution_times/dedispersion"),
        "gpu": (root.findtext("cuda_device_parameters/cuda_device/name") or "unknown"),
        "score_only": int(number("search_parameters/anneal_score_only")),
        "dm_trials": int(root.find("dedispersion_trials").attrib["count"]),
    }

