import setuptools

setuptools.setup(
    name="recognition_memorability_analysis",
    version="0.1.0",
    author="Zixu Zhao",
    author_email="zzhao2@uchicago.edu",
    description="model-predicted memorability and rCDA experiment",
    packages=setuptools.find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy",
        "pandas",
        "scipy",
        "statsmodels",
        "matplotlib",
        "mne",
        "pymatreader",
        "pymer4",  # also needs R with lme4 and lmerTest installed
        "rpy2",
    ],
)
