"""
KIRBy: Knowledge Integration by Representation Borrowing
Automated Representation Optimization Through Complexity-Guided Feature Selection
"""
from setuptools import setup, find_namespace_packages

setup(
    name="kirby",
    version="0.2.0",
    author="Adelaide Punt",
    description="Automated representation optimization through complexity-guided feature selection",
    long_description=(
        "KIRBy optimizes molecular and genomic representations by intelligently combining "
        "multiple feature types through complexity-guided selection."
    ),
    long_description_content_type="text/plain",
    packages=find_namespace_packages(where="src"),
    package_dir={"": "src"},
    include_package_data=True,
    python_requires=">=3.8",
    install_requires=[
        # Core
        "numpy>=1.26.4,<2",
        "pandas>=2.2.0,<3",
        "scipy>=1.11.4,<2",
        "scikit-learn>=1.6.1,<2",
        "tqdm>=4.66.0",
    ],
    extras_require={
        # =================================================================
        # MOLECULAR REPRESENTATIONS (organized by model type)
        # =================================================================

        # Fingerprints only (ECFP4, MACCS, PDV) - no extra deps, just RDKit
        # Install RDKit via: conda install -c conda-forge rdkit

        # HuggingFace transformers (ChemBERTa, MolFormer, SELFormer, ChemBERT)
        "transformers": [
            "torch>=2.0.0",
            "transformers>=4.41.0",
            "huggingface_hub>=0.16.0",
            "selfies>=2.1.1",  # For SELFormer
        ],

        # Graph neural networks (SchNet, MHG-GNN, MolCLR, GraphMVP)
        # NOTE: torch-scatter must be installed separately - see docs
        "gnn": [
            "torch>=2.0.0",
            "torch-geometric>=2.3.0",
            "ogb>=1.3.0",  # For GraphMVP OGB-style encoders
            "ase>=3.22.0",  # For SchNet/GraphMVP 3D
            # torch-scatter installed separately - see docs
        ],

        # External repos (GROVER) - need manual setup
        "grover": [
            "typed-argument-parser>=1.7.0",
            "descriptastorus>=2.6.0",
        ],

        # Chemformer - uses built-in tokenizer, no pysmilesutils needed

        # Uni-Mol (auto-downloads weights)
        "unimol": [
            "unimol-tools>=1.0.0",
        ],

        # mol2vec (needs wget of model_300dim.pkl)
        "mol2vec": [
            "gensim>=4.0.0",
            "mol2vec>=0.1",
        ],

        # Forward compatibility models (Phase 4)
        "forward_compat": [
            "minimol",
            "boltz",
            # GP-MoLFormer, IgT5: covered by transformers + sentencepiece
            # MolE: git clone https://github.com/recursionpharma/mole_public.git && pip install -e mole_public
            # MINT: git clone https://github.com/VarunUllanat/mint.git && pip install -e mint
            # ESM3: covered by esm package (same as ESM-C)
            # SaProt: uses transformers (HF) + ProstT5 for 3Di tokens
        ],

        # =================================================================
        # USE CASE BUNDLES
        # =================================================================

        # Minimal QSAR: fingerprints + basic ML
        "qsar-minimal": [
            "xgboost>=1.5.0",
            "lightgbm>=3.0.0",
            "catboost>=1.0.0",
        ],

        # Polaris Hub datasets (ADME-Fang benchmarks)
        "polaris": [
            "polaris-lib>=0.13.0",
        ],

        # Full QSAR: transformers + GNNs + GP models + descriptors
        "qsar": [
            "torch>=2.0.0",
            "torch-geometric>=2.3.0",
            "transformers>=4.41.0",
            "huggingface_hub>=0.16.0",
            "selfies>=2.1.1",
            "gensim>=4.0.0",
            "mol2vec>=0.1",
            "gpytorch>=1.9.0",
            "gauche>=0.1.0",
            "grakel>=0.1.8",
            "xgboost>=1.5.0",
            "lightgbm>=3.0.0",
            "catboost>=1.0.0",
            "mordred>=1.2.0",
            "networkx>=2.6",  # Explicit for contact graph features (also transitive via PyG)
            # fpocket: optional conda install for pocket detection
            # conda install -c conda-forge fpocket
        ],

        # Uncertainty quantification
        "uncertainty": [
            "gpytorch>=1.9.0",
            "gauche>=0.1.0",
            "quantile-forest>=1.2.0",
            "ngboost>=0.4.0",
            "torchbnn>=1.0.0",
            "mapie>=1.0",  # conformal prediction — backs kirby.uq.conformal
        ],

        # Label-noise experiments (the noise suite, and the noisy-label hybrid
        # search precompute in kirby.noise_spec). NOT on PyPI — installed from
        # the public source repo over https, so no GitHub SSH key is needed.
        # TODO: pin to the release tag once the author names it (@vX.Y.Z).
        "noise": [
            "noiseInject @ git+https://github.com/adpunt/noise_inject.git",
            # regression label-error score, a detector in n32 and n41
            "cleanlab>=2.6",
        ],

        # Feature importance / interpretability
        "interpret": [
            "shap>=0.42.0",
            # captum 0.8.0 deletes every layer's LRP rule after each
            # LRP.attribute call, so the LRP code of the per-series importance
            # methods sets the rules again before every batch. Every
            # importance measurement of that work was made on 0.8.0, and 0.7.0
            # has never been run with it, so 0.8.0 is the floor.
            "captum>=0.8.0",
            "lime>=0.2.0",
            "boruta>=0.3.0",
            "xgboost>=1.5.0",
            "lightgbm>=3.0.0",
        ],

        # Per-series and per-time-step input (samples x time steps x features):
        # aeon for QUANT, catch22, the TSFresh wrapper and the Signature
        # transform, tsai for the networks the importance methods are measured
        # on, tsfresh for the comprehensive feature set. Versions are the ones
        # installed on the Mac, where the per-series and per-time-step code was
        # written and measured. NUMBA_DISABLE_CUDA=1 must be set before
        # tsfresh is imported (setup.sh exports it).
        "timeseries": [
            "aeon>=1.3.0,<2",
            "tsai>=0.4.0,<0.5",
            "tsfresh>=0.21.2,<0.22",
        ],

        # =================================================================
        # DOMAIN-SPECIFIC
        # =================================================================

        # Antibody representations
        "antibody": [
            "torch>=2.0.0",
            "transformers>=4.41.0,<4.50.0",  # sapiens needs RobertaForMaskedLM (removed in 4.50+)
            "sentencepiece>=0.1.99",  # For ProtT5 tokenizer
            "biopython>=1.79",
            "requests>=2.26.0",
            "Levenshtein>=0.27,<1",  # MANDATORY: near-dup CV grouping (sequence_identity_clusters); difflib fallback gives different folds/groups_hash
            "ablang2",
            "ImmuneBuilder",  # ABodyBuilder2 for structure prediction
            "antifold",
            "sapiens",  # Sapiens humanness scoring (Merck/Sapiens)
            # ANARCI: conda install -c bioconda anarci
        ],

        # Drug-target affinity (DAVIS, KIBA)
        "dta": [
            "PyTDC>=0.4.0",
        ],

        # Reaction yield prediction (BH, Suzuki)
        "reaction": [
            "drfp",
            "rxnfp>=0.0.7",
            "chython>=1.0",
            "rxnmapper>=0.3.0",
            "chytorch",
            "chytorch-rxnmap",
        ],

        # TCGA genomics / histopathology
        "tcga": [
            "scanpy>=1.9.0",
            "anndata>=0.9.0",
            "gseapy>=1.0.0",
            "decoupler>=1.4.0",
            "requests>=2.26.0",
            "combat",  # pyComBat for batch correction across TSS sites
            "SigProfilerAssignment>=0.1.0",  # COSMIC mutational signatures
        ],

        # Medical imaging / genomics
        "bio": [
            "h5py>=3.7.0",
            "scikit-image>=0.19.0",
            "tensorflow>=2.10.0",
            "keras>=2.10.0",
            "timm>=0.9.0",
            "scanpy>=1.9.0",
            "anndata>=0.9.0",
            "gseapy>=1.0.0",
            "decoupler>=1.4.0",
        ],

        # Fine-tuning (LoRA, MLM, Geneformer)
        "finetune": [
            "torch>=2.0.0",
            "transformers>=4.41.0",
            "peft>=0.7.0,<0.13",
            "accelerate>=0.25.0",
            "bitsandbytes>=0.41.0",
        ],

        # =================================================================
        # DEVELOPMENT
        # =================================================================
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=3.0.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "Topic :: Scientific/Engineering :: Chemistry",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)