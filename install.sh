#!/bin/bash

# Installer script that sets up the python environment, 
# downloads the OptiX SDK (NVIDIA Developer Account still required) and compiles the otk-pyoptix package.
# When not using ana-/miniconda for the installation, 
# CMake, Python as well as python-venv have to be installed on the system
# Ensure your current NVIDIA Driver supports Cuda 12.8

OPTIX_VERSION="8.0.0"
BASE_DIR=$(dirname $(realpath $0)) # get path to git directory
echo Begin Installer

LOCAL_OPTIX="${BASE_DIR}/submodules/NVIDIA-OptiX-SDK-${OPTIX_VERSION}-linux64-x86_64"

CONDA_INSTALL=0

TMP_CUDA_DIR="/tmp/GaussianRayTracing"
CUDA_INSTALL_VENV=0

# print an error message in red font
error() {
    echo -e "\033[0;31m""$@""\033[0m" 1>&2
}

# asks for user input, returns 0 if yes, 1 for no
# $1 = <message to user>
yes_or_no() {
    while true; do
        read -p "$*
[y/n]: " yn
        case $yn in
            [Yy]*) return 0  ;;  
            [Nn]*) return 1  ;;
        esac
    done
}


# look if OptiX installer of given version can be found
find_optix_installer_downloads() {
    local OPTIX_INSTALLERS=$(ls ~/Downloads | grep -i "NVIDIA-OptiX-SDK-${OPTIX_VERSION}")
    echo ~/Downloads/${OPTIX_INSTALLERS[0]}
}


# check if given file exists
check_file_exists() {
    if [[ ! -f $1 ]]; then
        # File can not be read 
        error "File could not be found or read at '$1'" 
        return 1
    fi
    return 0
}

# Check if file with name <$1> exists in Downloads folder.
# Otherwise, download file from <$2> and check again
check_file_and_download() {
    local _NAME=$1
    local _URL=$2

    pushd ~/Downloads >&2 > /dev/null
    # check for file in ~/Downloads
    local _FILES=$(ls ~/Downloads | grep -i "${_NAME}")
    local _FILE=${_FILES[0]}
    check_file_exists ${_FILE}

    if [ $? -ne 0 ]; then
        error "${_NAME} was not found in Downloads folder, attempt to download"

        # Attempt to download file
        wget ${_URL}

        _FILES=$(ls ~/Downloads | grep -i "${_NAME}")
        _FILE=${_FILES[0]}
        check_file_exists ${_FILE}
        if [ $? -ne 0 ]; then
            error "${_NAME} could not be found or is invalid. Abort."
            exit $?
        fi
    else
        echo "${_NAME} was found in Downloads folder"
    fi

    popd >&2 > /dev/null
}

# installs optix sdk if necessary
check_optix_sdk() {
    # check for local OptiX SDK installation
    if [ ! -d ${LOCAL_OPTIX} ]; then
        error "No local installation was found at '${LOCAL_OPTIX}', try finding installer."
    else
        echo "Local unpacked OptiX SDK was found, continue installer."
        return 0
    fi

    # check for OptiX SDK installation script
    OPTIX_INSTALLER=$(find_optix_installer_downloads)
    check_file_exists ${OPTIX_INSTALLER}
    if [ $? -ne 0 ]; then
        error "No OptiX installer found in Downloads folder, attempt to download"
        # Download OptiX SDK
        # xdg-open https://developer.nvidia.com/downloads/designworks/optix/secure/8.1.0/NVIDIA-OptiX-SDK-8.1.0-linux64-x86_64-35015278.sh &
        echo "Download from https://developer.nvidia.com/downloads/designworks/optix/secure/${OPTIX_VERSION}/NVIDIA-OptiX-SDK-${OPTIX_VERSION}-linux64-x86_64.sh"
        xdg-open https://developer.nvidia.com/downloads/designworks/optix/secure/${OPTIX_VERSION}/NVIDIA-OptiX-SDK-${OPTIX_VERSION}-linux64-x86_64.sh &
        read -p "Press 'Enter' once the file is downloaded
        "
        OPTIX_INSTALLER=$(find_optix_installer_downloads)

        # File could not be found with default naming in ~/Downloads
        if [ ! -n ${OPTIX_INSTALLER} ]; then
            echo Please drag and drop the downloaded file into the command line
            read OPTIX_INSTALLER
            OPTIX_INSTALLER="${OPTIX_INSTALLER//\'}" # replace <'> from input (when dragging and dropping)
        fi

        check_file_exists ${OPTIX_INSTALLER}
        if [ $? -ne 0 ]; then
            error "OptiX Installer could not be found or is invalid. Abort."
            exit $?
        fi
    else
        echo "OptiX installer was found in Downloads folder"
    fi

    # run self extracting OptiX SDK Installer
    pushd ${BASE_DIR}/submodules >&2 > /dev/null
    bash ${OPTIX_INSTALLER} --include-subdir
    popd >&2 > /dev/null
}


# installs cuda locally into currently active cirtual environment (not conda!) if necessary
check_cuda() {
    # Check if Cuda toolkit 12.8 is installed locally (within current environment)
    # TODO more checks
    local CUDA_28=$("nvcc" --version 2>&1 | grep -i -c -E "release (12\.8)")
    if [ ${CUDA_28} -eq 0 ]; then
        error "No CUDA Toolkit present or invalid version."

        yes_or_no "Do you want to download the toolkit locally into the virtual environment?
Alternatively, you can install cuda for your entire system using" \
"'https://developer.nvidia.com/cuda-12-8-0-download-archive' or using anaconda."
        if [ $? -ne 0 ]; then
            # don't continue
            error "No valid CUDA Toolkit installation present. Abort."
            return 1
        fi
    else
        # CUDA is installed
        echo "Basic CUDA check passed"
        yes_or_no "Do you want to install the CUDA files locally nonetheless?"
        if [ $? -ne 0 ]; then
            return 0
        fi
    fi
    
    # check for CUDA archives
    check_file_and_download "cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz" "https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz"
    check_file_and_download "cuda_nvtx-linux-x86_64-12.8.90-archive.tar.xz" "https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvtx/linux-x86_64/cuda_nvtx-linux-x86_64-12.8.90-archive.tar.xz"
    check_file_and_download "cuda_cupti-linux-x86_64-12.8.90-archive.tar.xz" "https://developer.download.nvidia.com/compute/cuda/redist/cuda_cupti/linux-x86_64/cuda_cupti-linux-x86_64-12.8.90-archive.tar.xz"
    check_file_and_download "cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz" "https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz"
    check_file_and_download "cuda_cccl-linux-x86_64-12.8.90-archive.tar.xz" "https://developer.download.nvidia.com/compute/cuda/redist/cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.8.90-archive.tar.xz"
    check_file_and_download "libcublas-linux-x86_64-12.8.4.1-archive.tar.xz" "https://developer.download.nvidia.com/compute/cuda/redist/libcublas/linux-x86_64/libcublas-linux-x86_64-12.8.4.1-archive.tar.xz"

    # GLIBC 2.41 is currently incompatible with cuda
    # so instead we provide an older glibc version
    # check_file_and_download "glibc-2.35.tar.xz" "https://ftp.gnu.org/gnu/glibc/glibc-2.35.tar.xz"

    # This can also be fixed by slightly altering some nvidia headers

    # create new temporary folder and extract all libraries
    mkdir -p "${TMP_CUDA_DIR}"
    pushd ${TMP_CUDA_DIR} >&2 > /dev/null

    # unpack all downloaded files
    tar -xf ~/Downloads/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz
    tar -xf ~/Downloads/cuda_nvtx-linux-x86_64-12.8.90-archive.tar.xz
    tar -xf ~/Downloads/cuda_cupti-linux-x86_64-12.8.90-archive.tar.xz
    tar -xf ~/Downloads/cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz
    tar -xf ~/Downloads/cuda_cccl-linux-x86_64-12.8.90-archive.tar.xz
    tar -xf ~/Downloads/libcublas-linux-x86_64-12.8.4.1-archive.tar.xz

    # tar -xf ~/Downloads/glibc-2.35.tar.xz

    popd >&2 > /dev/null

    # requirements are met for copying CUDA
    CUDA_INSTALL_VENV=1
}


# check requirements and install automatically when applicable
system_requirements() {
    __REQ_EXIT=0
    # Check if CMake is installed
    if ! command -v "cmake" >&2 > /dev/null; then 
        error "Error: CMake is not installed"
        __REQ_EXIT=1
    fi

    # Check if python 3.10 upwards is installed
    PYTHON310_OR_LATER=$("python3" --version 2>&1 | grep -i -c -E "python (3\.1[0-9]\.)")
    if [ ${PYTHON310_OR_LATER} -eq 0 ]; then
        error "Installed Python version is too old or doesn't exist. 
Requires at least 3.10"
        __REQ_EXIT=1
    fi

    # Check if Cuda Toolkit is installed
    check_cuda
    if [ $? -ne 0 ]; then
        __REQ_EXIT=1
    fi

    if [ ${__REQ_EXIT} -ne 0 ]; then
        exit 1
    fi

    # install OptiX SDK
    check_optix_sdk
}

# remove all cached build files of submodules (in case system/environment changes)
clean_build() {
    rm -rf "${BASE_DIR}/submodules/otk-pyoptix/optix/build"
    rm -rf "${BASE_DIR}/submodules/simple-knn/build"
}

# install otk-pyoptix to new environment
install_pyoptix() {
    export PYOPTIX_CMAKE_ARGS="-DOptiX_INSTALL_DIR=${LOCAL_OPTIX}"
    pushd "${BASE_DIR}/submodules/otk-pyoptix/optix" >&2 > /dev/null
    pip install $(realpath .)
    popd >&2 > /dev/null
}

# install simple-knn to new environment
install_simple_knn() {
    pushd "${BASE_DIR}/submodules/simple-knn" >&2 > /dev/null
    # requires access to torch packages, pyproject.toml not provided
    pip install --no-build-isolation $(realpath .)
    popd >&2 > /dev/null
}

# check for virtual environments
# create and activate virtual environment if not existent yet
check_venv() {
    local VENV_DIR="${BASE_DIR}/venv"
    local VENV_EXISTS=0
    if [ -z "$VIRTUAL_ENV" ]; then
        # no virtual environment activated
        echo "No virtual environment currently activated"
    else
        # environment already activated
        VENV_EXISTS=1
        echo "virtual environment '$( basename ${VIRTUAL_ENV} )' currently activated"
        # check if venv has project dir as root
        if [[ "$VIRTUAL_ENV" == "$BASE_DIR"* ]]; then
            echo "current virtual environment is located in git repository. Continue installation"
            return 0
        fi
    fi

    # check if local virtual environment exists (assume stored as 'venv')
    if [ ! -d "${VENV_DIR}" ]; then
        echo -e "No virtual environment can be found locally in the base directory\n"
        yes_or_no "Do you want to create a new virtual environment (recommended)?
Alternatively, you can create and activate your own virtual environment or use the currently activated."
        if [ $? -ne 0 ]; then
            if [ $VENV_EXISTS -eq 0 ]; then
                error "Installation aborted due to missing virtual environment"
                return 1
            else
                # install into currently activated venv
                echo "Install packages into ${VIRTUAL_ENV}. Continue installation"
                return 0
            fi
        fi
        # create new environment
        python3 -m venv ${VENV_DIR} && echo "created virtual environment 'venv' at '${VENV_DIR}'"
        if [ $? -ne 0 ]; then
            error "Failed creating new virtual environment. Ensure that you have writing permissions and that the venv package exists."
            error "You can install it with \033[0;32m'sudo apt install python3-venv'\033[0m"
            return 1
        fi
    fi
    
    # activate local virtual environment (only for the duration of the script!)
    echo "Activate local virtual environment for installation script"
    . "${VENV_DIR}/bin/activate"
    return 0
}


python_installer() {
    system_requirements

    # test virtual environment
    check_venv

    if [ ${CUDA_INSTALL_VENV} -eq 1 ]; then
        # system_requirements copied cuda files into "${TMP_CUDA_DIR}"
        # place these files into the virtual environment for a local CUDA installation
        echo "Copy CUDA into virtual environment"

        cp -av "${TMP_CUDA_DIR}/cuda_cudart-linux-x86_64-12.8.90-archive/include/." "${BASE_DIR}/venv/include/"
        cp -av "${TMP_CUDA_DIR}/cuda_cudart-linux-x86_64-12.8.90-archive/lib/." "${BASE_DIR}/venv/lib/"

        cp -av "${TMP_CUDA_DIR}/cuda_cupti-linux-x86_64-12.8.90-archive/include/." "${BASE_DIR}/venv/include/"
        cp -av "${TMP_CUDA_DIR}/cuda_cupti-linux-x86_64-12.8.90-archive/lib/." "${BASE_DIR}/venv/lib/"

        cp -av "${TMP_CUDA_DIR}/cuda_nvcc-linux-x86_64-12.8.93-archive/include/." "${BASE_DIR}/venv/include/"
        cp -av "${TMP_CUDA_DIR}/cuda_nvcc-linux-x86_64-12.8.93-archive/bin/." "${BASE_DIR}/venv/bin/"
        cp -av "${TMP_CUDA_DIR}/cuda_nvcc-linux-x86_64-12.8.93-archive/lib/." "${BASE_DIR}/venv/lib/"
        cp -av "${TMP_CUDA_DIR}/cuda_nvcc-linux-x86_64-12.8.93-archive/nvvm/." "${BASE_DIR}/venv/nvvm/"

        cp -av "${TMP_CUDA_DIR}/cuda_nvtx-linux-x86_64-12.8.90-archive/include/." "${BASE_DIR}/venv/include/"
        cp -av "${TMP_CUDA_DIR}/cuda_nvtx-linux-x86_64-12.8.90-archive/lib/." "${BASE_DIR}/venv/lib/"
        
        cp -av "${TMP_CUDA_DIR}/cuda_cccl-linux-x86_64-12.8.90-archive/include/." "${BASE_DIR}/venv/include/"
        cp -av "${TMP_CUDA_DIR}/cuda_cccl-linux-x86_64-12.8.90-archive/lib/." "${BASE_DIR}/venv/lib/"        
        
        cp -av "${TMP_CUDA_DIR}/libcublas-linux-x86_64-12.8.4.1-archive/include/." "${BASE_DIR}/venv/include/"
        cp -av "${TMP_CUDA_DIR}/libcublas-linux-x86_64-12.8.4.1-archive/lib/." "${BASE_DIR}/venv/lib/"        

        # Wait till all copies are finished
        sync

        GLIBC_241_OR_LATER=$("ldd" --version 2>&1 | grep -i -c -E "2\.4[1-9]")
        if [ ${GLIBC_241_OR_LATER} -ne 0 ]; then
            # Currently CUDA is incompatible with glibc 2.41
            # Fix this by altering nvidia header files
            error "Warning: GLIBC 2.41 or newer currently not compatible with CUDA out of the box."
            error "Modifiying CUDA header files to enable compilation."
            local __MATH_H="${BASE_DIR}/venv/include/crt/math_functions.h"
            for _DECLARED in "cospi(double x)" "cospif(float x)" "sinpi(double x)" "sinpif(float x)"
            do
                echo ${__MATH_H} ${_DECLARED}
                local _SED_CMD="s|${_DECLARED};|${_DECLARED} noexcept(true);|g"
                $( sed -i "${__MATH_H}" -e "${_SED_CMD}" )
            done
        fi

        # clean up tmp directory
        rm -rf "${TMP_CUDA_DIR}"
    fi

    # install basic requirements
    echo "Begin installing python packages"
    pip install -r ${BASE_DIR}/requirements.txt
    
    # compile and install local packages
    clean_build
    install_pyoptix
    install_simple_knn
}


conda_installer() {
    conda env create -f ${BASE_DIR}/environment.yml 
    eval "$(conda shell.bash hook)"
    conda activate gaussian_raytracing

    if [ $? -ne 0 ]; then
        error "Activating the newly created environment went wrong, please check the logs and retry."
        return 1
    fi

    # check if installation went ok
    system_requirements
    
    # compile and install local packages
    clean_build
    install_pyoptix
    install_simple_knn

    echo "done
#
# To activate this environment, use
#
#     $ conda activate gaussian_raytracing
#"
}


# AT LAST, start the installer
# check if conda is installed
if command -v "conda" >&2 > /dev/null; then
    yes_or_no "A conda instance was found on your system, do you want to create an anaconda environment instead of a python virtual environment?" && CONDA_INSTALL=1
fi

if [ ${CONDA_INSTALL} -eq 1 ]; then
    conda_installer
else
    python_installer
fi
exit
