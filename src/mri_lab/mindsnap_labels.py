"""BrainChop v1.2.0 mindsnap foreground labels, ids 1-103 in order (id 0 is background).

Copied from upstream src/models/mindsnap/colormap.json (MIT); the installed wheel omits it.
Names are verbatim, including the asterisk in "Thalamus-Proper*".
"""

_NAMES = (
    "ctx-lh-bankssts", "ctx-lh-caudalanteriorcingulate", "ctx-lh-caudalmiddlefrontal",
    "ctx-lh-cuneus", "ctx-lh-entorhinal", "ctx-lh-fusiform", "ctx-lh-inferiorparietal",
    "ctx-lh-inferiortemporal", "ctx-lh-isthmuscingulate", "ctx-lh-lateraloccipital",
    "ctx-lh-lateralorbitofrontal", "ctx-lh-lingual", "ctx-lh-medialorbitofrontal",
    "ctx-lh-middletemporal", "ctx-lh-parahippocampal", "ctx-lh-paracentral",
    "ctx-lh-parsopercularis", "ctx-lh-parsorbitalis", "ctx-lh-parstriangularis",
    "ctx-lh-pericalcarine", "ctx-lh-postcentral", "ctx-lh-posteriorcingulate", "ctx-lh-precentral",
    "ctx-lh-precuneus", "ctx-lh-rostralanteriorcingulate", "ctx-lh-rostralmiddlefrontal",
    "ctx-lh-superiorfrontal", "ctx-lh-superiorparietal", "ctx-lh-superiortemporal",
    "ctx-lh-supramarginal", "ctx-lh-frontalpole", "ctx-lh-temporalpole",
    "ctx-lh-transversetemporal", "ctx-lh-insula", "ctx-rh-bankssts",
    "ctx-rh-caudalanteriorcingulate", "ctx-rh-caudalmiddlefrontal", "ctx-rh-cuneus",
    "ctx-rh-entorhinal", "ctx-rh-fusiform", "ctx-rh-inferiorparietal", "ctx-rh-inferiortemporal",
    "ctx-rh-isthmuscingulate", "ctx-rh-lateraloccipital", "ctx-rh-lateralorbitofrontal",
    "ctx-rh-lingual", "ctx-rh-medialorbitofrontal", "ctx-rh-middletemporal",
    "ctx-rh-parahippocampal", "ctx-rh-paracentral", "ctx-rh-parsopercularis",
    "ctx-rh-parsorbitalis", "ctx-rh-parstriangularis", "ctx-rh-pericalcarine", "ctx-rh-postcentral",
    "ctx-rh-posteriorcingulate", "ctx-rh-precentral", "ctx-rh-precuneus",
    "ctx-rh-rostralanteriorcingulate", "ctx-rh-rostralmiddlefrontal", "ctx-rh-superiorfrontal",
    "ctx-rh-superiorparietal", "ctx-rh-superiortemporal", "ctx-rh-supramarginal",
    "ctx-rh-frontalpole", "ctx-rh-temporalpole", "ctx-rh-transversetemporal", "ctx-rh-insula",
    "Left-Thalamus-Proper*", "Right-Thalamus-Proper*", "Left-Caudate", "Right-Caudate",
    "Left-Putamen", "Right-Putamen", "Left-Pallidum", "Right-Pallidum", "Left-Hippocampus",
    "Right-Hippocampus", "Left-Amygdala", "Right-Amygdala", "Left-Accumbens-area",
    "Right-Accumbens-area", "Left-VentralDC", "Right-VentralDC", "Left-Cerebral-White-Matter",
    "Right-Cerebral-White-Matter", "Left-Lateral-Ventricle", "Left-Inf-Lat-Vent",
    "Right-Lateral-Ventricle", "Right-Inf-Lat-Vent", "3rd-Ventricle", "4th-Ventricle", "CSF",
    "Brain-Stem", "Left-Cerebellum-White-Matter", "Right-Cerebellum-White-Matter",
    "Left-Cerebellum-Cortex", "Right-Cerebellum-Cortex", "CC_Posterior", "CC_Mid_Posterior",
    "CC_Central", "CC_Mid_Anterior", "CC_Anterior",
)

_COLORS = (
    "#196428", "#7d64a0", "#641900", "#dc1464", "#dc140a", "#b4dc8c", "#dc3cdc", "#b42878",
    "#8c148c", "#141e8c", "#234b32", "#e18c8c", "#c8234b", "#a06432", "#14dc3c", "#3cdc3c",
    "#dcb48c", "#146432", "#dc3c14", "#78643c", "#dc1414", "#dcb4dc", "#3c14dc", "#a08cb4",
    "#50148c", "#4b327d", "#14dca0", "#14b48c", "#8cdcdc", "#50a014", "#640064", "#464646",
    "#9696c8", "#ffc020", "#196428", "#7d64a0", "#641900", "#dc1464", "#dc140a", "#b4dc8c",
    "#dc3cdc", "#b42878", "#8c148c", "#141e8c", "#234b32", "#e18c8c", "#c8234b", "#a06432",
    "#14dc3c", "#3cdc3c", "#dcb48c", "#146432", "#dc3c14", "#78643c", "#dc1414", "#dcb4dc",
    "#3c14dc", "#a08cb4", "#50148c", "#4b327d", "#14dca0", "#14b48c", "#8cdcdc", "#50a014",
    "#640064", "#464646", "#9696c8", "#ffc020", "#00760e", "#00760e", "#7abadc", "#7abadc",
    "#ec0db0", "#ec0db0", "#0c30ff", "#0d30ff", "#dcd814", "#dcd814", "#67ffff", "#67ffff",
    "#ffa500", "#ffa500", "#a52a2a", "#a52a2a", "#f5f5f5", "#f5f5f5", "#781286", "#c43afa",
    "#781286", "#c43afa", "#ccb68e", "#2acca4", "#3c3c3c", "#779fb0", "#dcf8a4", "#dcf8a4",
    "#e69422", "#e69422", "#000040", "#000070", "#0000a0", "#0000d0", "#0000ff",
)

LABELS: dict[int, str] = dict(enumerate(_NAMES, start=1))
LABEL_COLORS: dict[int, str] = dict(enumerate(_COLORS, start=1))
