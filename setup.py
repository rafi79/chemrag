from setuptools import setup, find_packages

setup(
    name            = "chemrag",
    version         = "1.0.0",
    description     = "Chemistry-Aware Retrieval-Augmented Pipeline "
                      "for Reaction Condition Prediction",
    author          = "ChemRAG Authors",
    python_requires = ">=3.9",
    packages        = find_packages(),
    install_requires = [
        "rdkit>=2023.3.1",
        "drfp>=1.1.0",
        "faiss-cpu>=1.7.4",
        "numpy>=1.24.0",
        "pandas>=1.5.0",
        "scikit-learn>=1.2.0",
        "tqdm>=4.65.0",
        "pyyaml>=6.0",
    ],
    extras_require = {
        "gpu": ["faiss-gpu>=1.7.4"],
        "notebooks": ["jupyter", "matplotlib", "seaborn"],
    },
    entry_points = {
        "console_scripts": [
            "chemrag-predict  = scripts.run_prediction:main",
            "chemrag-evaluate = scripts.run_evaluation:main",
            "chemrag-build    = scripts.build_index:main",
        ]
    },
)
