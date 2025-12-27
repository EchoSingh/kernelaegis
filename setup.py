from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="kernelaegis",
    version="0.1.0",
    author="Aditya Singh",
    author_email="your.email@example.com",
    description="AI-Powered Linux Kernel Behavior Predictor",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/EchoSingh/kernelaegis",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: System Administrators",
        "Topic :: System :: Monitoring",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Operating System :: POSIX :: Linux",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "scikit-learn>=1.0.0",
        "tensorflow>=2.8.0",
        "psutil>=5.8.0",
        "matplotlib>=3.4.0",
        "plotly>=5.3.0",
        "pyyaml>=6.0",
        "click>=8.0.0",
        "flask>=2.0.0",
        "dash>=2.0.0",
    ],
    entry_points={
        "console_scripts": [
            "kernelaegis=kernelaegis.cli:main",
        ],
    },
    include_package_data=True,
    package_data={
        "kernelaegis": ["config/*.yaml"],
    },
)
