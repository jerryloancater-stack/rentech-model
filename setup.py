"""Setup configuration for rentech-model."""

from setuptools import find_packages, setup

with open("README.md", encoding="utf-8") as f:
    long_description = f.read()

with open("requirements.txt") as f:
    install_requires = [
        line.strip()
        for line in f
        if line.strip() and not line.startswith("#")
    ]

setup(
    name="rentech-model",
    version="0.1.0",
    description="Renaissance Technologies-inspired quantitative trading framework",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="RenTech Model",
    python_requires=">=3.10",
    packages=find_packages(exclude=["tests*", "notebooks*", "scripts*"]),
    install_requires=install_requires,
    entry_points={
        "console_scripts": [
            "rentech-backtest=scripts.run_backtest:main",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Financial and Insurance Industry",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Office/Business :: Financial :: Investment",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords="quantitative finance trading backtesting momentum mean-reversion HMM PCA",
)
