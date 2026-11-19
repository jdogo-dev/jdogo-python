from setuptools import setup, find_packages

setup(
    name="jdogo",
    version="2.0.0",
    description="Ultra-compact, LLM-optimized serialization format and context management SDK for Python",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    author="JDogo Project",
    author_email="info@jdogo.com",
    url="https://github.com/khaledmos3ad/jdogo",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules"
    ],
    python_requires=">=3.9",
    entry_points={
        "console_scripts": [
            "jdogo=jdogo.cli:main",
        ],
    },
)
