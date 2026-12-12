"""Minimal local XML reader if the optional analysis skill is unavailable."""
import xml.etree.ElementTree as ET

def read_overview(path):
    root=ET.parse(path).getroot()
    get=lambda node:float(root.findtext(node))
    return dict(dm_trials=int(root.find('dedispersion_trials').attrib['count']),
                dm=get('dedispersion_trials/trial'),fft_size=int(get('search_parameters/size')),
                n_harmonic_levels=int(get('search_parameters/nharmonics')),
                score_only=int(get('search_parameters/anneal_score_only')),
                frequency_min_hz=get('search_parameters/min_freq'),frequency_max_hz=get('search_parameters/max_freq'))
