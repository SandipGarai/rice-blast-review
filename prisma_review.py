# %%
from collections import Counter
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

DECISIONS = {
    0:  ("Include", "", "CNN / Object Detection", "Faster R-CNN for real-time rice leaf blast + brown spot + hispa; accuracy 98.09–99.25%; real-field + public dataset; RPN architecture"),
    1:  ("Exclude", "No digital tech — nanoparticle fungicide delivery (prochloraz@MSN-pectin)", "", ""),
    2:  ("Include", "", "CNN / Transfer Learning", "InceptionV3 VGG16 VGG19 ResNet50 comparison; ResNet50 best: 99.75% accuracy; 2000 images; Gradio web app deployment"),
    3:  ("Include", "", "Spectroscopy / ML", "Pre-symptomatic blast detection via leaf spectroscopy + ML + feature selection; asymptomatic-to-mild stage detection"),
    4:  ("Exclude", "No digital tech — review of molecular blast resistance genetics", "", ""),
    5:  ("Exclude", "No digital tech — silica nanoparticles for biotic/abiotic stress protection", "", ""),
    6:  ("Include", "", "CNN / Image Classification", "Automated CNN for paddy leaf disease including blast; addresses image background complexity and symptom variability"),
    7:  ("Exclude", "No digital tech — AgNPs seed metabolic reprogramming for salt tolerance and blast resistance", "", ""),
    8:  ("Include", "", "CNN / GAN / Data Augmentation", "GCL hybrid model: augmentation fusion + CNN; addresses data scarcity for paddy disease detection"),
    9:  ("Exclude", "No primary digital tech — transcriptional profiling of M. oryzae infection biology", "", ""),
    10: ("Include", "", "UAV / Object Detection (YOLO) / IoT", "T-YOLO-Rice: UAV + IoT + enhanced tiny YOLO networks for aerial paddy disease detection in Asia-Pacific"),
    11: ("Include", "", "ML / Severity Prediction", "Hybrid ML model for blast severity prediction; uses environmental + image features; farmer decision support"),
    12: ("Include", "", "ML / Transfer Learning", "Compares ML and DL + transfer learning for rice disease detection; three model architectures evaluated"),
    13: ("Exclude", "No digital tech — review of genetic broad-spectrum disease resistance in rice", "", ""),
    14: ("Exclude", "No digital tech — live cell imaging for M. oryzae cell biology (biology study)", "", ""),
    15: ("Include", "", "Object Detection / Transformer", "Improved Detection Transformer (DETR-based) for rice leaf disease; addresses multiple co-occurring diseases; small object focus"),
    16: ("Exclude", "No primary digital tech — narrative review of blast threats and conventional management", "", ""),
    17: ("Exclude", "No digital tech — Bacillus biocontrol using iturin and fengycin lipopeptides", "", ""),
    18: ("Exclude", "No digital tech — transcriptome analysis of rice-M. oryzae response mechanisms", "", ""),
    19: ("Exclude", "Wrong disease — Rhizoctonia solani sheath blight focus, not rice blast", "", ""),
    20: ("Exclude", "No digital tech — ZnO nanoparticles for blast antifungal activity", "", ""),
    21: ("Exclude", "No digital tech — spray-induced RNAi (dsRNA) gene silencing against M. oryzae", "", ""),
    22: ("Include", "", "ML / Image Processing", "Multi-class disease detection using Modified Lemurs Optimization Algorithm + filter-based feature transform on thermal imaging"),
    23: ("Exclude", "No digital tech — biological/biorational management review of blast diseases", "", ""),
    24: ("Exclude", "No digital tech — breeding and genomic tools for blast resistance development", "", ""),
    25: ("Include", "", "CNN / Transfer Learning", "Pre-trained CNN (VGG AlexNet GoogLeNet) for rice disease classification; transfer learning approach"),
    26: ("Include", "", "CNN / Hyperspectral / Spectral Analysis", "CNN-based wavelength selection for spectral characteristics of blast; DL integrated with spectral imaging"),
    27: ("Include", "", "Object Detection (YOLO)", "YOLO for leaf blast and brown spot identification; mobile/field-deployable detection system"),
    28: ("Exclude", "No primary digital tech — review of host resistance and pathogen pathogenicity strategies", "", ""),
    29: ("Exclude", "No digital tech — NLR immune receptor evolution study", "", ""),
    30: ("Exclude", "Wrong crop — blast resistance in finger millet, not rice", "", ""),
    31: ("Include", "", "AI / ML / DL (Systematic Review)", "Systematic review of DL for rice disease diagnosis 2021–2024; covers CNN RNN transfer learning; identifies trends and gaps"),
    32: ("Exclude", "No digital tech; no rice blast focus — AgNPs from Cytobacillus firmus for antimicrobial use", "", ""),
    33: ("Exclude", "No digital tech — ergosterol membrane function in M. oryzae virulence", "", ""),
    34: ("Exclude", "No digital tech — pH-responsive ZIF-8 MOF nanocarrier for fungicide delivery", "", ""),
    35: ("Exclude", "No primary digital tech — general rice disease diagnostic approaches review (conventional)", "", ""),
    36: ("Exclude", "No digital tech — effector-triggered susceptibility mechanisms in M. oryzae", "", ""),
    37: ("Include", "", "CNN / Image Classification", "ICAI-V4 novel CNN for rice disease classification including blast; addresses imbalanced datasets"),
    38: ("Include", "", "ML / Epidemiological Prediction", "ML (MLP SVM Elman RNN) for blast occurrence prediction from weather data; identifies key environmental factors; Korea"),
    39: ("Exclude", "No primary digital tech — gene interaction network analysis (bioinformatics)", "", ""),
    40: ("Exclude", "No primary digital tech — transcriptome/metabolome for dual resistance biology", "", ""),
    41: ("Include", "", "CNN / Object Detection", "Faster R-CNN for early detection of blast brown spot sheath blight leaf streak; field-scale monitoring"),
    42: ("Include", "", "IoT / Edge Computing / ML", "RiceBioS: Edge-as-a-Service platform; ML on edge devices for biotic stress detection in remote fields"),
    43: ("Include", "", "ML / Spectral Analysis / Sensor", "ELM + adaptive-weight immune PSO for blast severity classification; fused spectral + texture features; NIR/VIS"),
    44: ("Include", "", "ML / Image Classification", "ML for rice seed blast detection in Pakistan; image processing + classical ML"),
    45: ("Exclude", "No digital tech — Streptomyces endophyte for growth-defense trade-off in rice", "", ""),
    46: ("Include", "", "Deep Learning / Remote Sensing", "DL for blast analysis using remote sensing images; large-scale field monitoring; spectral + spatial features"),
    47: ("Exclude", "No digital tech — molecular mechanosensor for appressorium tension visualization (biophysics)", "", ""),
    48: ("Exclude", "No primary digital tech — structural genomics of effector adaptive evolution", "", ""),
    49: ("Exclude", "No digital tech — aromatic rice cultivar evaluation for nutrition and blast resistance", "", ""),
    50: ("Exclude", "No digital tech — MoPah1 phosphatidate phosphatase in M. oryzae lipid metabolism", "", ""),
    51: ("Exclude", "Wrong crop — M. grisea blast in pearl millet, not rice", "", ""),
    52: ("Exclude", "No primary digital tech — phyllosphere microbiome profiling (16S rRNA metagenomics)", "", ""),
    53: ("Exclude", "No digital tech — MoOpy2 protein function in M. oryzae development and pathogenicity", "", ""),
    54: ("Include", "", "CNN / Image Classification", "Indonesian CNN for rice leaf disease classification including blast; Southeast Asia agricultural context"),
    55: ("Exclude", "No digital tech — phosphoproteomics of M. oryzae infection-related development", "", ""),
    56: ("Exclude", "No digital tech — NLR allelic compatibility engineering for effector recognition", "", ""),
    57: ("Exclude", "No primary digital tech — phyllosphere microbiome metabarcoding", "", ""),
    58: ("Exclude", "No digital tech — rice miR1432 regulation of yield and blast resistance", "", ""),
    59: ("Include", "", "CNN / Hyperspectral Imaging", "1D deep CNN for blast severity classification from hyperspectral data; fused spectral + texture features; non-destructive"),
    60: ("Exclude", "No digital tech — review of avirulence and resistance gene-for-gene interactions", "", ""),
    61: ("Exclude", "No digital tech — Scutellaria baicalensis phytochemicals for antifungal activity", "", ""),
    62: ("Include", "", "Object Detection (YOLOv8) / Edge Deployment", "RGC-YOLOv8: lightweight multi-scale detection for embedded devices; SPPF + structural reparameterization; field deployment"),
    63: ("Exclude", "No digital tech — rice miR530 regulation of blast resistance yield and maturity", "", ""),
    64: ("Exclude", "No primary digital tech — metabolomics and enzyme activity for panicle blast defense", "", ""),
    65: ("Exclude", "No digital tech — strategies for durable blast resistance in sub-Saharan Africa", "", ""),
    66: ("Exclude", "No digital tech — synthetic NLR engineering for extended blast resistance spectra", "", ""),
    67: ("Include", "", "Deep Learning / Image Classification", "DL for rice disease identification; diverse disease morphology; comparative DL architecture analysis"),
    68: ("Include", "", "Spectroscopy / ML / Severity Assessment", "Spectral characterization + univariate/multivariate ML for blast severity; hyperspectral + multispectral; India context"),
    69: ("Exclude", "No digital tech — citronellal antifungal mechanism against M. oryzae cell wall", "", ""),
    70: ("Include", "", "AI / ML / Epidemiological Prediction", "AI for multi-rice disease prediction using agrometeorological parameters; Maharashtra context; multi-disease framework"),
    71: ("Exclude", "In-silico drug discovery (molecular docking) — not agricultural digital management technology", "", ""),
    72: ("Include", "", "AI / ANN / Disease Detection", "Optimized ANN for blast detection; addresses dataset imbalance; reliable diagnostic performance"),
    73: ("Exclude", "No digital tech — Rab7/Retromer endolysosomal trafficking in M. oryzae (cell biology)", "", ""),
    74: ("Exclude", "No digital tech — trehalose-6-phosphate homeostasis in M. oryzae development", "", ""),
    75: ("Exclude", "No digital tech — host-induced gene silencing (HIGS/RNAi) against M. oryzae", "", ""),
    76: ("Include", "", "ML / SVM / Disease Prediction", "SVM optimization for blast prediction; class imbalance handling; feature selection for blast predictors"),
    77: ("Include", "", "CNN / Image Classification", "Improved CNN for rice disease spot detection including blast; multi-scale feature extraction"),
    78: ("Exclude", "No digital tech — eIF3k domain protein in M. oryzae conidiogenesis and pathogenicity", "", ""),
    79: ("Exclude", "No digital tech — PoTea1 kelch domain protein in appressorium cell polarization", "", ""),
    80: ("Include", "", "Spectroscopy / ML / Sensor", "Raman spectroscopy + SVM for blast-resistant seed classification; non-destructive; rapid resistance screening"),
    81: ("Exclude", "No digital tech — calcium chloride seed priming for rice stress tolerance", "", ""),
    82: ("Include", "", "CNN / Transfer Learning (VGG16)", "VGG16 migration learning for rice disease identification; addresses overfitting with limited agricultural datasets"),
    83: ("Exclude", "No digital tech — secondary metabolite biosynthesis in Pyricularia oryzae", "", ""),
    84: ("Include", "", "Vision Transformer / CNN", "ResViT-Rice: ResNet + Vision Transformer hybrid for blast + brown spot; integrates local and global feature extraction"),
    85: ("Exclude", "No digital tech — Microbacterium testaceum endophyte for blast suppression", "", ""),
    86: ("Exclude", "No digital tech — nutrient signalling and immune response crosstalk in rice", "", ""),
    87: ("Exclude", "No digital tech — ESCRT-0 complex in M. oryzae development and pathogenicity", "", ""),
    88: ("Exclude", "No digital tech — CRISPR-Cas9 review for rice improvement (gene editing ≠ AI/IoT)", "", ""),
    89: ("Include", "", "Object Detection (YOLOv8)", "Pyramid-YOLOv8: multi-scale pyramid structure for rice leaf blast; optimized for small lesion detection"),
    90: ("Include", "", "UAV / Deep Learning", "UAV imagery + DL for rice blast resistance assessment; high-throughput field phenotyping"),
    91: ("Exclude", "No digital tech — Bacillus vallismortis biocontrol of M. oryzae", "", ""),
    92: ("Exclude", "No digital tech — DUF740 (OsSRDP) gene function in climate resilience and blast tolerance", "", ""),
    93: ("Include", "", "UAV / Hyperspectral / Attention Transformer", "MS-STNet: multi-scale integrator selection attention transformer on UAV hyperspectral for early blast detection"),
    94: ("Exclude", "No digital ag tech — GNP lateral flow immunoassay for isoprothiolane residue detection", "", ""),
    95: ("Exclude", "No digital tech — OsNHO1 glycerol kinase regulation of blast and bacterial blight", "", ""),
    96: ("Include", "", "CNN / Transfer Learning (ResNet50)", "ResNet50 for Philippine rice disease detection including blast; regional context; ImageNet transfer learning"),
    97: ("Exclude", "No primary digital tech — review of blast status and management challenges in India", "", ""),
    98: ("Include", "", "Hyperspectral Imaging / ML", "Hyperspectral-based blast severity classification across growth stages; SVM + PLS-DA; stage-specific spectral signatures"),
    99: ("Exclude", "No digital tech — beneficial microorganism review for biotic stress mitigation", "", ""),
    100: ("Include", "", "Object Detection (YOLO) / Deep Learning", "RLDD-YOLOv11: YOLOv11 for rice leaf disease detection; lightweight multi-feature architecture for agricultural intelligence"),
    101: ("Exclude", "No digital tech — OsCSLD4 cellulose synthase-like protein in growth-defense trade-off", "", ""),
    102: ("Exclude", "No primary digital tech — comparative transcriptome/sRNA in Brachypodium-M. oryzae pathosystem", "", ""),
    103: ("Exclude", "No digital tech — leaf endophytic firmicutes for antifungal antibiosis and ISR", "", ""),
    104: ("Include", "", "UAV / Remote Sensing / ML / Vegetation Index", "UAV + novel RBVI blast-specific index + ML for early leaf blast; pre-symptomatic detection; field-validated"),
    105: ("Exclude", "No digital tech; wrong focus — kasugamycin transport in Ricinus communis seedlings", "", ""),
    106: ("Include", "", "CNN / Neural Architecture Search", "BB-BC-CNN: evolutionary neural architecture optimization (big bang-big crunch) for rice disease detection"),
    107: ("Exclude", "No digital tech — Bacillus subtilis JN005 for M. oryzae biocontrol", "", ""),
    108: ("Exclude", "No primary digital tech — transcriptomic/metabolomic of chitosan nanoparticles vs. M. oryzae", "", ""),
    109: ("Exclude", "No digital tech — extrachromosomal circular DNA in M. oryzae genome plasticity", "", ""),
    110: ("Exclude", "No digital tech — review of effector biology in rice blast fungus", "", ""),
    111: ("Exclude", "No digital tech — review of genetic resistance strategies for rice blast", "", ""),
    112: ("Exclude", "In-silico drug design — strobilurin fungicide structural investigation", "", ""),
    113: ("Include", "", "NIR Spectroscopy / ML / Sensor", "NIR spectroscopy + ML for rapid blast resistance identification in rice seeds; replaces tedious manual testing"),
    114: ("Exclude", "No digital tech — haplotype-resolved genome assembly and CSSL for wild rice", "", ""),
    115: ("Include", "", "Deep Learning / Image Classification", "DL model for early paddy leaf disease prediction including blast; addresses pre-symptomatic detection stage"),
    116: ("Exclude", "No digital tech — MoPtep1 peroxisome-targeting effector in M. oryzae virulence", "", ""),
    117: ("Exclude", "No digital tech — iron/manganese lipoxygenase diversity in fungal pathogens (review)", "", ""),
    118: ("Include", "", "Deep Learning / Transfer Learning", "Deep transfer learning for automated blast detection; no abstract available — included on clear title basis"),
    119: ("Exclude", "No digital tech — laboratory growth and manipulation guide for M. oryzae (protocols)", "", ""),
    120: ("Include", "", "Vision Transformer / Severity Estimation", "ViT for rice leaf disease detection and severity estimation; precision agriculture; smallholder accessibility focus"),
    121: ("Exclude", "No digital tech — polyphasic characterization and transcriptomics of M. testaceum endophyte", "", ""),
    122: ("Exclude", "No digital tech — rice pectin structural alteration and blast susceptibility", "", ""),
    123: ("Include", "", "IoT / Edge-Cloud Computing", "AgriTalk: IoT platform integrating cloud-fog-edge for smart agriculture; rice disease detection application case"),
    124: ("Include", "", "Image Processing / ML / Feature Extraction", "Otsu thresholding + Thepade SBTC features; RGB image segmentation + ML classification pipeline for blast"),
    125: ("Exclude", "No digital tech — MoVps13 vacuolar protein-sorting in M. oryzae conidiogenesis", "", ""),
    126: ("Exclude", "No digital tech — lncRNA profiling of M. oryzae during host infection (genomics)", "", ""),
    127: ("Exclude", "Wrong crop — M. grisea pathogenic variability in pearl millet in India", "", ""),
    128: ("Include", "", "Deep Learning / Object Detection / Microscopy", "DL for M. oryzae spore detection in microscopic images; benchmark dataset; quantitative spore counting for inoculum monitoring"),
    129: ("Include", "", "Deep Learning / Semantic Segmentation", "SegNet AI-based segmentation for fungal/bacterial rice disease lesions; addresses image quality challenges for blast detection"),
    130: ("Include", "", "Spectroscopy / Spectral Analysis", "Leaf spectral analysis for blast, bacterial blight, sheath blight differentiation in Philippines; field-scale spectroscopic monitoring"),
    131: ("Exclude", "No digital tech — OsNLP2 NIN-like protein regulating ferroptosis and immunity to M. oryzae", "", ""),
    132: ("Include", "", "IoT / Smart Agriculture", "IoT-enabled smart solution for rice disease detection yield prediction and remediation; Sri Lanka; integrated IoT-ML platform"),
    133: ("Exclude", "No primary digital tech — comparative secretome analysis of M. oryzae (proteomics)", "", ""),
    134: ("Include", "", "Deep Learning / CNN", "DL and ML CNN for automatic leaf blast detection at variable spatial resolution; no abstract — included on title basis"),
    135: ("Include", "", "Object Detection (YOLO/SSD) / Lightweight", "SSD-YOLO + SENet attention mechanism; lightweight rice disease detection with improved feature channel weighting"),
    136: ("Exclude", "No digital tech — candidate gene accumulation for broad-spectrum blast resistance", "", ""),
    137: ("Exclude", "No digital tech — biocontrol bacteria screening in wild rice rhizosphere", "", ""),
    138: ("Exclude", "No digital tech — CIPK31 kinase regulation of potassium levels and blast defense", "", ""),
    139: ("Exclude", "No digital tech — review of biotechnological methods for blast-robust rice cultivars", "", ""),
    140: ("Exclude", "No primary digital tech — computational PPI prediction as bioinformatics biology tool", "", ""),
    141: ("Exclude", "No digital tech — review of M. oryzae avirulence effectors in blast resistance", "", ""),
    142: ("Exclude", "No digital tech — OsLOX9 lipoxygenase for jasmonate biosynthesis and blast resistance", "", ""),
    143: ("Exclude", "No digital tech — UVB sensitivity and CPD photolyase in M. oryzae biotic stress response", "", ""),
    144: ("Exclude", "No digital tech — clerodane diterpenoids from Polyalthia longifolia for antifungal activity", "", ""),
    145: ("Exclude", "No digital tech — phytopathogen co-culture for biocontrol agent isolation", "", ""),
    146: ("Exclude", "Wrong crop — wheat blast (M. oryzae Triticum pathotype) in Brazil", "", ""),
    147: ("Include", "", "Hyperspectral Imaging / ML", "Hyperspectral imaging for early rice leaf blast; distinguishes blast from nutrient deficiency; field experiment"),
    148: ("Include", "", "ML / Smart Agriculture / Image Processing", "Colour slicing + GLCM + Random Forest for leaf blast; smart agriculture framework; automated field-applicable system"),
    149: ("Include", "", "Deep Belief Network / ML / Optimization", "Hybrid DBN + Particle Swarm Optimization for rice disease classification including blast; cold-region context"),
    150: ("Include", "", "CNN / Architecture Optimization", "WOACW_SimpleNet: chaos optimization for CNN hyperparameters; automated tuning for blast detection"),
    151: ("Include", "", "ML / Mobile Application", "RGB images + k-means clustering + colour indices for blast vs. brown spot; towards mobile app field solution"),
    152: ("Exclude", "No digital tech — OsPRMT5-OsAGO2/miR1875 module in rice immunity to blast", "", ""),
    153: ("Exclude", "No digital ag tech — paper-based sensor for tricyclazole fungicide residue detection", "", ""),
    154: ("Exclude", "No digital tech — von Willebrand Factor A gene family for blast resistance (genomics)", "", ""),
    155: ("Exclude", "No digital tech — OsGF14C gene in salinity tolerance and blast resistance trade-off", "", ""),
    156: ("Exclude", "No digital tech — Bacillus licheniformis protein secretion weakening M. oryzae cell wall", "", ""),
    157: ("Exclude", "No digital tech — MoHTR3 nuclear effector modulating host defence signalling", "", ""),
    158: ("Include", "", "Deep Learning / CNN / Multi-class Classification", "Multi-class rice disease classification (blast hispa brown spot healthy) using image resizing + CNN; 4-class DL"),
    159: ("Exclude", "No digital tech — OsLHT1 amino acid transporter in leaf senescence and blast resistance", "", ""),
    160: ("Exclude", "No digital tech — key transcription factors for M. oryzae blast disease sporulation", "", ""),
    161: ("Include", "", "CNN / Mobile App", "Android-based CNN for rice and chili disease detection including blast; mobile deployment for farmer access"),
    162: ("Exclude", "In-silico drug discovery — natural fungicide molecular docking (not ag-digital management)", "", ""),
    163: ("Include", "", "Hyperspectral Remote Sensing / ML", "Hyperspectral remote sensing for blast severity assessment; wavelength feature selection; India context"),
    164: ("Exclude", "No digital tech; no abstract — endophytic microorganism characterization for biocontrol", "", ""),
    165: ("Exclude", "No digital tech — Pams1 appressorium membrane protein for infection structure maturation", "", ""),
    166: ("Exclude", "No digital tech — Bacillus subtilis KLBMPGC81 biocontrol mechanism against M. oryzae", "", ""),
    167: ("Exclude", "No digital tech — MoMas3/MoMas5 appressoria-specific proteins in biotrophic growth", "", ""),
    168: ("Include", "", "CNN / Transfer Learning (VGG19)", "VGG19-enhanced CNN for paddy leaf disease including blast; improved feature extraction over baseline VGG19"),
    169: ("Exclude", "No digital tech — peroxisome dynamics and ROS accumulation during blast infection", "", ""),
    170: ("Exclude", "No digital tech — de-nitrosylation coordination of appressorium function in M. oryzae", "", ""),
    171: ("Exclude", "No primary digital tech — geographic distribution and phylogenetics of Pyricularia species", "", ""),
    172: ("Exclude", "No digital tech — ZnO nanoparticles foliar application against blast under biotic stress", "", ""),
    173: ("Exclude", "No digital tech — MoDES1 sphingolipid pathway gene in M. oryzae conidiation", "", ""),
    174: ("Exclude", "No digital tech — caffeine-mediated Ca2+ for biotic stress resistance in rice", "", ""),
    175: ("Include", "", "Image Processing / ML", "Paddy leaf blast + brown spot detection algorithm; image processing pipeline with classification"),
    176: ("Include", "", "Deep Learning / Anomaly Detection", "Anomaly detection + CNN for rice blast classification in breeding; automated disease scoring replaces manual evaluation"),
    177: ("Exclude", "No digital tech — feruloyl esterase Fae1 in M. oryzae host colonization", "", ""),
    178: ("Include", "", "ANN / LSTM / Epidemiological Prediction", "FFNN + LSTM for blast epidemic prediction in Korea; combines environmental datasets; comparative ANN optimization"),
    179: ("Exclude", "No digital tech — OsMED16/OsMED25 mediator complex in biotic/abiotic stress", "", ""),
    180: ("Exclude", "No digital tech — Piper extract + biofertilizer for blast control in Bali red rice", "", ""),
    181: ("Exclude", "No digital tech; wrong focus — kasugamycin as chiral selector in capillary electrophoresis", "", ""),
    182: ("Include", "", "Deep Learning / Spectral Indices / Remote Sensing", "Multilayer optimized DL + spectral indices for blast prediction; integrates remote sensing with neural optimization"),
    183: ("Include", "", "Remote Sensing / Spectroscopy / ML", "Integrated aerial + ground multiscale reflectance spectroscopy + ML for blast and SPAD estimation; UAV-ground fusion"),
    184: ("Exclude", "No digital tech — MoPax1 paxillin MAP kinase signalling in blast infection", "", ""),
    185: ("Exclude", "No digital tech — genetic diversity of Kam Sweet Rice ecotype in Guizhou China", "", ""),
    186: ("Exclude", "No digital tech — OsHRC gene loss for blast resistance without yield penalty", "", ""),
    187: ("Include", "", "Object Detection (YOLOv8) / Lightweight", "Lightweight YOLOv8 for rice blast detection; prevents large-scale yield losses via timely field detection"),
    188: ("Exclude", "No digital tech — tropospheric ozone × M. oryzae blast interaction on rice physiology", "", ""),
    189: ("Include", "", "UAV / Deep Learning / Feature Fusion", "Hybrid handcrafted + deep feature fusion from UAV for blast resistance identification; addresses data insufficiency in breeding"),
    190: ("Include", "", "CNN / Deep Learning / Field Images", "Multi-layer CNN for paddy blast field image identification; no abstract — included on clear title basis"),
    191: ("Include", "", "CNN / Transfer Learning (AlexNet)", "AlexNet transfer learning for bacterial blight + brown spot + blast; camera radial distance accuracy study"),
    192: ("Exclude", "In-silico drug discovery — ML virtual screening of phytochemicals against M. oryzae", "", ""),
    193: ("Exclude", "Wrong disease — rice false smut detection (not blast) using YOLOv8n", "", ""),
    194: ("Exclude", "No digital tech — low nitrogen input enriching Massilia bacteria for blast resistance", "", ""),
    195: ("Exclude", "No digital tech — maize chitinase gene transfer for rice blast resistance", "", ""),
    196: ("Exclude", "No digital tech — PGPR for sustainable blast management in Indonesia", "", ""),
    197: ("Exclude", "No digital tech — soil silicon + host resistance effects on planthoppers and blast", "", ""),
    198: ("Exclude", "No digital tech — phosphatidylethanolamine/ferroptosis in M. oryzae appressorium", "", ""),
    199: ("Exclude", "No digital tech — lignin nanocarrier fungicide delivery system", "", ""),
    200: ("Include", "", "Explainable AI (CAM) / Deep Learning", "Class Activation Map for blast disease identification and lesion localization; XAI enabling spatial disease mapping"),
    201: ("Include", "", "CNN / Transfer Learning / Comparative Study", "Comparison of ResNet50 VGG16 MobileNetV3-Small for rice disease detection; benchmark study with accuracy metrics"),
    202: ("Include", "", "UAV / Remote Sensing (Review)", "Comprehensive review of UAV remote sensing for rice disease detection and management; spectral spatial temporal capabilities"),
    203: ("Exclude", "No digital tech — multi-omics investigation of citral antifungal mechanism against M. oryzae", "", ""),
    204: ("Exclude", "No digital tech — MoADE12 adenylosuccinate synthase in M. oryzae pathogenicity", "", ""),
    205: ("Exclude", "No primary digital tech — population genetics of Vietnamese P. oryzae (microsatellites)", "", ""),
    206: ("Exclude", "No digital tech — OsMYA1 actin motor protein in rice secretory defense", "", ""),
    207: ("Exclude", "No digital tech — OsCATC disruption repressing starch metabolism and blast resistance", "", ""),
    208: ("Exclude", "No digital tech — transcriptomics of seaweed biostimulant priming against blast", "", ""),
    209: ("Exclude", "No digital tech — MoTwf twinfilin in actin assembly and M. oryzae pathogenesis", "", ""),
    210: ("Exclude", "No digital tech — deep eutectic solvent nanodelivery system for blast treatment", "", ""),
    211: ("Include", "", "Object Detection (YOLOv8) / Edge Computing / IoT", "Lightweight YOLOv8 for real-time blast detection on edge devices; IoT integration for precision agriculture"),
    212: ("Exclude", "No primary digital tech — review of blast and sheath blight management (conventional)", "", ""),
    213: ("Exclude", "No digital tech — phytotoxicity of azoxystrobin/pyraclostrobin in rice leaves", "", ""),
    214: ("Exclude", "No digital tech — MoAfo1 membrane protein for surface signal sensing in M. oryzae", "", ""),
    215: ("Exclude", "No digital tech — marker-assisted selection for drought-tolerant blast-resistant rice", "", ""),
    216: ("Exclude", "No digital tech — live cell imaging of M. oryzae appressorium infection biology", "", ""),
    217: ("Include", "", "Deep Learning / CNN / Comparative Analysis", "Performance analysis of multiple DL models for rice disease detection; accuracy precision recall F1 for blast"),
    218: ("Exclude", "No digital tech — BIP1 bZIP transcription factor in M. oryzae appressorium infection", "", ""),
    219: ("Exclude", "No digital tech — Pseudomonas alcaliphila Ej2 biocontrol effects on rice microbiome", "", ""),
    220: ("Exclude", "No digital tech — marker-assisted pedigree breeding for blast and bacterial blight resistance", "", ""),
    221: ("Exclude", "No digital tech — OsNBL1 protein in rice senescence disease resistance salt tolerance", "", ""),
    222: ("Exclude", "No digital tech — OsFBX388-OsFIP1-OsCatA module ROS homeostasis and disease resistance", "", ""),
    223: ("Include", "", "CNN / Real-time Detection", "Real-time CNN for rice leaf disease identification including blast brown spot bacterial blight; 2025 deployment-ready"),
    224: ("Include", "", "CNN / Severity Classification / Smart Agriculture", "Boundary-based CNN for disease classification + severity estimation + automatic insecticide injection integration"),
    225: ("Exclude", "No digital tech; no abstract — rhizospheric microbes for blast management", "", ""),
    226: ("Exclude", "Wrong crop — wheat blast PPI in-silico study (bioinformatics); not rice blast management", "", ""),
    227: ("Include", "", "Object Detection (YOLO) / Multi-disease", "YOLO-DP: detects 15 rice diseases + pests including blast; comprehensive field monitoring model"),
    228: ("Exclude", "No digital tech — OsPUB41 E3 ubiquitin ligase repressing blast resistance", "", ""),
    229: ("Exclude", "No digital tech — male fertility and microconidia as spermatia in Pyricularia oryzae", "", ""),
    230: ("Include", "", "Object Detection (YOLOv8) / Loss Function Optimization", "YOLOv8 + Wise-IoU loss function for improved rice disease detection; scale variability addressed"),
    231: ("Exclude", "No digital tech — molecular evolution of Pi-d2 blast resistance gene in Oryza", "", ""),
    232: ("Include", "", "Fuzzy Logic / Neural Network / Image Processing", "Fuzzy logic + probabilistic neural network with fractional differential segmentation for rice pathogen recognition"),
    233: ("Include", "", "IoT / CNN (ResNeXt-50) / Smart Agriculture", "IoT wireless system + ResNeXt-50 for smart irrigation and disease prediction; integrated agri-IoT platform"),
    234: ("Exclude", "No digital tech — transcriptomic/metabolomic of Piz-t resistance against M. oryzae", "", ""),
    235: ("Include", "", "Deep Learning / Early Warning System", "Application-oriented DL for early blast warning in Taiwan; no abstract — included on title basis"),
    236: ("Exclude", "No digital tech — QTL mapping and transcriptome for upland rice leaf blast resistance", "", ""),
    237: ("Exclude", "No digital tech — manganese lipoxygenase gene family diversity review", "", ""),
    238: ("Exclude", "No digital tech — AvrPik-D effector targeting OsRBCS4 to suppress rice immunity", "", ""),
    239: ("Include", "", "IoT Sensors / Electronic Nose / ML", "MOS sensor array (e-nose) + multi-modal data optimization for symptomless-stage blast detection; non-visual sensing"),
    240: ("Exclude", "No digital tech — tandem DNA repeats in M. oryzae effector gene expression regulation", "", ""),
    241: ("Exclude", "No digital tech — rice breeding line selection for biotic/abiotic stress resistance", "", ""),
    242: ("Exclude", "No digital tech — Pita2 gene NB-ARC domain for broad-spectrum blast resistance (MAS)", "", ""),
    243: ("Exclude", "No digital tech — Csn5 COP9 signalosome regulating autophagy in M. oryzae", "", ""),
    244: ("Include", "", "CNN / Deep Learning / Image Classification", "Deep CNN for paddy rice disease identification including blast; comprehensive multi-class image classification"),
    245: ("Exclude", "No digital tech — cell wall components and gene expression in autotetraploid rice", "", ""),
    246: ("Exclude", "No digital tech — RNA recognition motif proteins in NLR gene pairs and chloroplast immunity", "", ""),
    247: ("Include", "", "CNN (MobileNetV2) / Severity Classification", "MobileNetV2 for rice leaf blast severity classification; Indonesian context; lightweight mobile deployment"),
    248: ("Include", "", "UAV / Semantic Segmentation / Attention Mechanism", "ConvGAM: novel semantic segmentation + attention mechanism for UAV panicle blast detection"),
    249: ("Exclude", "No digital tech — ZnO nanoparticle bio-fabrication for blast control", "", ""),
    250: ("Include", "", "Semantic Segmentation (U-Net)", "Optimized U-Net for rice leaf blast semantic segmentation; pixel-level disease delineation; Indonesia"),
    251: ("Exclude", "No digital tech — carbon dots as eco-friendly blast management (nanomaterial)", "", ""),
    252: ("Exclude", "No digital tech — genome resequencing of Mahsuri and blast-resistant mutant line", "", ""),
    253: ("Exclude", "No digital tech — review of fungal pathogenicity mechanisms in rice and wheat blast", "", ""),
    254: ("Exclude", "No digital tech — OsCAMTA3 calmodulin-binding activator in blast resistance", "", ""),
    255: ("Exclude", "No digital tech — MoCA1 mitochondrial carbonic anhydrase in M. oryzae pathogenesis", "", ""),
    256: ("Exclude", "No digital tech — endophytic fungi for rice blast suppression and growth promotion", "", ""),
    257: ("Exclude", "No digital tech — H2S/S-sulfhydration in M. oryzae infectivity and autophagy", "", ""),
    258: ("Include", "", "ML / Severity Prediction / Climate Data", "ML + K-means SMOTE class balancing for blast severity prediction from climate variables; addresses class imbalance"),
    259: ("Include", "", "CNN / Novel Architecture", "DepMulti-Net: novel CNN for rice disease/pest identification; complex background interference; efficient design"),
    260: ("Include", "", "Fluorescence Imaging / Pre-symptomatic Detection", "Chlorophyll fluorescence imaging for pre-symptomatic blast and brown spot diagnosis; detects before visible lesions"),
    261: ("Include", "", "CNN / Deep Learning / Optimizer Comparison", "Deep CNN with SGD vs ADAM optimizer comparison for rice disease including blast; training strategy analysis"),
    262: ("Exclude", "Wrong crop — wheat blast mineral nutrient analysis in Bangladesh", "", ""),
    263: ("Include", "", "Hyperspectral Imaging", "Hyperspectral imaging for nitrogen × blast interaction assessment in rice; biotic-abiotic spectral signatures"),
    264: ("Exclude", "No digital tech — transcriptome/metabolome of 9-phenanthrol toxicity in M. oryzae", "", ""),
    265: ("Exclude", "No digital tech — MoMih1 phosphatase in M. oryzae asexual development and pathogenicity", "", ""),
    266: ("Include", "", "UAV / Semi-supervised Learning", "Semi-supervised contrastive unpaired translation network (GAN-based) for early blast detection from UAV images"),
    267: ("Exclude", "No digital tech — novel Pik-W25 allele from wild rice for extended blast resistance", "", ""),
    268: ("Include", "", "AI / High-throughput Phenotyping", "AI-powered blast disease level evaluation in wild rice germplasm; accelerates breeding resistance identification"),
    269: ("Exclude", "No digital tech — irrigated and rain-fed rice breeding review for Uganda", "", ""),
    270: ("Include", "", "ML / Disease Detection", "Comparison of ML techniques for blast disease detection (M. grisea); multiple classifier evaluation"),
    271: ("Exclude", "No digital tech — OsCPK5/OsCPK13 kinases and NLR-dependent resistance in rice", "", ""),
    272: ("Include", "", "CNN / Image Collection System", "Intelligent rice disease image collection via CNN + feature matching; automated data collection for blast monitoring"),
    273: ("Exclude", "No digital tech — blast fungus effector Zn-finger binding to Exo70 exocyst subunit", "", ""),
    274: ("Exclude", "No digital tech — QTL mapping for leaf and neck blast resistance (molecular genetics)", "", ""),
    275: ("Exclude", "No digital tech — phthalide/oxindole compounds from Pleurotus ostreatus for pathogen inhibition", "", ""),
    276: ("Exclude", "No digital tech — silicon amendment on lead pollution + M. oryzae blast infection", "", ""),
    277: ("Exclude", "No digital tech — CRISPR/Cas9 genome editing system in Pyricularia oryzae", "", ""),
    278: ("Include", "", "Deep Learning / Hybrid Architecture", "Hybrid DL for rice (blast) and potato disease detection; multi-crop real-time detection; accuracy-speed balance"),
    279: ("Exclude", "No digital tech — Bacillus subtilis UD1022 biocontrol against M. oryzae", "", ""),
    280: ("Exclude", "No primary digital tech — RNN for genomic supernumerary chromosome detection (bioinformatics)", "", ""),
    281: ("Include", "", "UAV / Precision Application", "UAV + lecithin adjuvants for reduced pesticide dosage and drift; precision spraying for blast management"),
    282: ("Exclude", "No digital tech; no abstract — OsUGT706E2 regulation of blast tolerance", "", ""),
    283: ("Exclude", "No digital tech — QTL pyramiding for multi-stress tolerant rice variety development", "", ""),
    284: ("Include", "", "CNN-LSTM / Severity Classification", "CNN-LSTM hybrid for automated severity classification of rice panicle blast; temporal severity progression modeling"),
    285: ("Include", "", "ML / Disease Detection", "ML for blast detection and classification; image processing features + multiple classifier comparison"),
    286: ("Include", "", "Hyperspectral / Remote Sensing / Vegetation Index", "New hyperspectral geometry ratio index for blast monitoring leaf to canopy scale; multi-scale detection"),
    287: ("Exclude", "No digital tech — upland rice yield ability and grain quality evaluation", "", ""),
    288: ("Include", "", "CNN / Transfer Learning", "CNN + transfer learning optimization for rice leaf disease identification; systematic architecture evaluation"),
    289: ("Exclude", "No digital tech — MoYpd1p phosphotransferase in M. oryzae osmotic stress phosphorelay", "", ""),
    290: ("Exclude", "No digital tech — OsHyPRP16 stress promoter driving Pi54 resistance in transgenic rice", "", ""),
    291: ("Exclude", "No primary digital tech — RFdiffusion for effector PPI prediction (computational biology)", "", ""),
    292: ("Exclude", "No digital tech — Yuan Longping legacy and Chinese rice research achievements (historical)", "", ""),
    293: ("Exclude", "No digital tech — difenoconazole degradation by microbial consortium (environmental microbiology)", "", ""),
    294: ("Exclude", "No digital tech — fatty acid elongase complex in M. oryzae cell membrane and pathogenesis", "", ""),
    295: ("Exclude", "Wrong crop — wheat genotype development for Bipolaris leaf blight tolerance in Bangladesh", "", ""),
    296: ("Exclude", "No digital tech; no abstract — M. oryzae pathogenic variability in Telangana India", "", ""),
    297: ("Exclude", "No primary digital tech — climate change impact on rice/cassava pests (broad review)", "", ""),
    298: ("Exclude", "No digital tech — bacterial volatile impact on rice seedling growth and blast defense", "", ""),
    299: ("Exclude", "No digital tech — interfamily co-receptor transfer restoring fungal resistance in rice", "", ""),
    300: ("Exclude", "No digital tech — M. oryzae acyl-CoA binding protein in membrane fluidity for colonization", "", ""),
    301: ("Exclude", "No primary digital tech — plant protection policy/survey in Asia-Pacific", "", ""),
    302: ("Exclude", "No digital tech — P. oryzae population structure and pathogenicity in Mali", "", ""),
    303: ("Exclude", "No digital tech — septin GTPase-dependent invasive growth in M. oryzae (cell biology)", "", ""),
    304: ("Include", "", "Remote Sensing / Satellite", "Sentinel-2 satellite remote sensing for blast monitoring in Bomba rice at Albufera Natural Park Spain; NDVI-based"),
    305: ("Include", "", "Semantic Segmentation / Lightweight Deep Learning", "Improved DeepLabv3+ lightweight segmentation model for rice leaf spot; field deployment focus"),
    306: ("Include", "", "CNN (MobileNetV2) / Lightweight", "Lightweight MobileNetV2 for rice disease identification including blast; mobile/embedded deployment optimized"),
    307: ("Include", "", "Deep Learning / Hyperspectral / Seed Detection", "DL + hyperspectral imaging for rapid blast-infected rice seed identification; seed-level early detection"),
    308: ("Exclude", "No digital tech — morphological/molecular analysis of blast and brown spot fungal species", "", ""),
    309: ("Exclude", "No digital tech — clotrimazole disrupting ergosterol biosynthesis in M. oryzae", "", ""),
    310: ("Exclude", "No digital tech — Nap1 nucleosome assembly protein in M. oryzae development", "", ""),
    311: ("Exclude", "No digital ag tech — UAV-sprayed fungicide residue analysis in rice straw (analytical chemistry)", "", ""),
    312: ("Exclude", "No digital tech — Waitea circinata volatile compound profile vs. M. oryzae (biocontrol)", "", ""),
    313: ("Exclude", "No digital tech — blast-resistant rice varieties through marker-assisted selection", "", ""),
    314: ("Include", "", "Computer Vision / Deep Learning", "Computer vision + DL for unhealthy paddy leaf identification including blast; foundational CV approach"),
    315: ("Exclude", "No digital tech — review of durable disease resistance in staple food crops", "", ""),
    316: ("Include", "", "Object Detection (YOLOv8) / Spore Detection / Microscopy", "YOLO-RBSD: YOLOv8 for blast spore detection in microscopic images; spore density quantification for field monitoring"),
    317: ("Exclude", "No primary digital ag tech — NatProCP database for natural product drug discovery", "", ""),
    318: ("Exclude", "No primary digital tech — molecular breeding approaches review for blast management", "", ""),
    319: ("Exclude", "No digital tech — structural mechanism of NLR integrated domain engineering", "", ""),
}

# Load workbook
wb = load_workbook(
    'prisma_04_fulltext_review_sheet.xlsx')
ws = wb.active

# Find column indices (1-based)
header = {cell.value: cell.column for cell in ws[1]}
col_dec = header.get('Decision')
col_excl = header.get('Exclude_Reason')
col_tech = header.get('Tech_Category')
col_notes = header.get('Notes')
print(
    f"Columns: Decision={col_dec}, Exclude_Reason={col_excl}, Tech_Category={col_tech}, Notes={col_notes}")

# Colour fills
GREEN_FILL = PatternFill("solid", fgColor="C6EFCE")
RED_FILL = PatternFill("solid", fgColor="FFC7CE")
BLUE_FILL = PatternFill("solid", fgColor="BDD7EE")
YELLOW_FILL = PatternFill("solid", fgColor="FFEB9C")
GREEN_FONT = Font(color="276221", bold=True)
RED_FONT = Font(color="9C0006", bold=True)
BLUE_FONT = Font(color="1F3864")
DARK_FONT = Font(color="1A1A1A")
WRAP_ALIGN = Alignment(wrap_text=True, vertical='top')

# Set column widths
ws.column_dimensions[get_column_letter(col_dec)].width = 10
ws.column_dimensions[get_column_letter(col_excl)].width = 45
ws.column_dimensions[get_column_letter(col_tech)].width = 35
ws.column_dimensions[get_column_letter(col_notes)].width = 60

# Write decisions — rows start at 2 (row 1 = header)
for row_idx, (decision, excl_reason, tech_cat, notes_text) in DECISIONS.items():
    excel_row = row_idx + 2  # 0-indexed → excel row

    dec_cell = ws.cell(row=excel_row, column=col_dec)
    excl_cell = ws.cell(row=excel_row, column=col_excl)
    tech_cell = ws.cell(row=excel_row, column=col_tech)
    notes_cell = ws.cell(row=excel_row, column=col_notes)

    dec_cell.value = decision
    excl_cell.value = excl_reason
    tech_cell.value = tech_cat
    notes_cell.value = notes_text

    for cell in [dec_cell, excl_cell, tech_cell, notes_cell]:
        cell.alignment = WRAP_ALIGN

    if decision == "Include":
        dec_cell.fill = GREEN_FILL
        dec_cell.font = GREEN_FONT
        tech_cell.fill = BLUE_FILL
        tech_cell.font = BLUE_FONT
        notes_cell.fill = YELLOW_FILL
        notes_cell.font = DARK_FONT
    else:
        dec_cell.fill = RED_FILL
        dec_cell.font = RED_FONT
        excl_cell.font = Font(color="595959", italic=True)

    # Set row height for readability
    ws.row_dimensions[excel_row].height = 45

# Style header row
header_fill = PatternFill("solid", fgColor="1F3864")
for cell in ws[1]:
    cell.fill = header_fill
    cell.font = Font(bold=True, color="FFFFFF", size=10)
    cell.alignment = Alignment(
        horizontal='center', vertical='center', wrap_text=True)
ws.row_dimensions[1].height = 28

# Freeze top row
ws.freeze_panes = 'A2'

out_path = 'prisma_04_fulltext_review_REVIEWED.xlsx'
wb.save(out_path)
print(f"\nSaved → {out_path}")

# Print summary
inc = sum(1 for v in DECISIONS.values() if v[0] == "Include")
exc = sum(1 for v in DECISIONS.values() if v[0] == "Exclude")
print(f"\n{'='*50}")
print(f"MANUAL REVIEW SUMMARY")
print(f"{'='*50}")
print(f"Total records reviewed : 320")
print(f"INCLUDED               : {inc}")
print(f"EXCLUDED               : {exc}")
print(f"Inclusion rate         : {inc/320*100:.1f}%")

# Tech category breakdown
cats = [v[2] for v in DECISIONS.values() if v[0] == "Include" and v[2]]
cat_counter = Counter()
for c in cats:
    # Split on "/" and "/" to get primary
    primary = c.split("/")[0].strip()
    cat_counter[primary] += 1
print(f"\nTechnology Category Breakdown:")
for cat, cnt in cat_counter.most_common():
    print(f"  {cat:40s}: {cnt}")

# %%
