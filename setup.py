"""
Setup file for package installation.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="image-classifier",
    version="1.0.0",
    author="Your Name",
    description="Enterprise-grade CNN image classification system",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.9",
    install_requires=[
        "tensorflow>=2.13.0",
        "keras>=2.13.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.3.0",
        "Pillow>=10.0.0",
        "matplotlib>=3.7.0",
        "python-dotenv>=1.0.0",
    ],
    entry_points={
        'console_scripts': [
            'train-categories=scripts.train_categories:main',
            'train-components=scripts.train_components:main',
            'predict=scripts.predict:main',
        ],
    },
)
