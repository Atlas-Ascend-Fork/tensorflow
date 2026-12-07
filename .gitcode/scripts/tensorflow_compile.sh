#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set -e
function LOG_DO() {
    local date_time
    local BPurple='\e[1;35m'
    local Purple='\e[0;35m'
    local Color_Off='\e[0m'
    date_time=$(date +%Y%m%d-%H%M%S)
    echo -e "${BPurple}[Command]${Color_Off} ${date_time} ${Purple}$*${Color_Off}"
    "$@"
}
if [[ "${task_name}" == *ubuntu24* ]]; then
    if sudo update-alternatives --set gcc /usr/bin/gcc-16 2>/dev/null; then
        echo "Switched to gcc-16"
    elif sudo update-alternatives --set gcc /usr/bin/gcc-15 2>/dev/null; then
        echo "Switched to gcc-15"
    elif sudo update-alternatives --set gcc /usr/bin/gcc-14 2>/dev/null; then
        echo "gcc-16/15 not available, fell back to gcc-14"
    fi
else
    if [[ -f "/opt/rh/devtoolset-7/enable" ]]; then
        echo "source devtoolset"
        source /opt/rh/devtoolset-7/enable
    fi
fi
if gcc --version | head -n1 | grep -q "15\."; then
    rm -rf /home/jenkins/opensource/lib_cache
    if [ -d /home/jenkins/opensource/gcc15 ]; then
        rm -rf /home/jenkins/opensource/gcc15/lib_cache/abseil-cpp
        rm -rf /home/jenkins/opensource/gcc15/lib_cache/device/abseil-cpp
        ln -s /home/jenkins/opensource/gcc15/lib_cache/ /home/jenkins/opensource/lib_cache
    elif [ -d /home/jenkins/opensource/gcc15x86 ]; then
        rm -rf /home/jenkins/opensource/gcc15x86/lib_cache/abseil-cpp
        rm -rf /home/jenkins/opensource/gcc15x86/lib_cache/device/abseil-cpp
        ln -s /home/jenkins/opensource/gcc15x86/lib_cache/ /home/jenkins/opensource/lib_cache
    fi
else
    gcc --version
    rm -rf /home/jenkins/opensource/lib_cache
    ln -s /home/jenkins/opensource/ubuntu20/lib_cache /home/jenkins/opensource/lib_cache
fi
gcc --version
THREAD_NUMBER=${THREAD_NUMBER:-$(nproc)}

source /home/jenkins/Ascend/cann/bin/setenv.bash

echo "Build ${REPOSITORY_NAME}."
cd ${WORKSPACE}/ || exit

# -----------------------------------------------------------------------------------------------------------
# Pre-place the TensorFlow source archive from the local mirror so that cmake does not have to download it
# from GitHub at configure time (github.com is not reliably reachable from the build nodes, which makes the
# gate fail intermittently). cmake/tensorflow.cmake fetches v1.15.0.zip through FetchContent/ExternalProject,
# and ExternalProject skips the download when the archive already exists in its download directory with a
# matching hash (otherwise it removes the file and falls back to the original GitHub URL), so a missing or
# corrupted mirror copy only restores the previous behaviour and can never break the build.
# Download directory = default ExternalProject PREFIX <name>-prefix/src, evaluated inside the FetchContent
# sub-build: <CMAKE_BINARY_DIR>/_deps/tensorflow-subbuild/tensorflow-populate-prefix/src/<archive>
# where <CMAKE_BINARY_DIR> is build/tfadapter (see scripts/build.sh).
# -----------------------------------------------------------------------------------------------------------
function prepare_tensorflow_zip() {
    local tf_zip_name="v1.15.0.zip"
    # Keep in sync with URL_HASH in cmake/tensorflow.cmake
    local tf_zip_md5="0ad811d8d59f56ecc1a6032af997ec1d"
    local tf_mirror_dir="${ASCEND_3RD_LIB_PATH:-/home/jenkins/opensource}"
    local tf_download_dir="${WORKSPACE}/build/tfadapter/_deps/tensorflow-subbuild/tensorflow-populate-prefix/src"
    local tf_zip_mirror=""
    local tf_actual_md5=""
    local candidate=""
    for candidate in "${tf_mirror_dir}/${tf_zip_name}" \
                     "${tf_mirror_dir}/tensorflow-1.15.0.zip" \
                     "${tf_mirror_dir}/libs/tensorflow/${tf_zip_name}" \
                     "/home/jenkins/opensource/${tf_zip_name}" \
                     "/home/jenkins/opensource/tensorflow-1.15.0.zip"; do
        if [ -f "${candidate}" ]; then
            tf_zip_mirror="${candidate}"
            break
        fi
    done
    # Not at a known location: do a bounded search below the mirror directory.
    if [ -z "${tf_zip_mirror}" ] && [ -d "${tf_mirror_dir}" ]; then
        tf_zip_mirror=$(find "${tf_mirror_dir}" -maxdepth 3 -type f \( -name "${tf_zip_name}" -o -name "tensorflow-1.15.0.zip" \) 2>/dev/null | head -n 1)
    fi
    if [ -z "${tf_zip_mirror}" ]; then
        echo "[WARN] ${tf_zip_name} is not available under the mirror directory ${tf_mirror_dir}, cmake will download it from GitHub."
        echo "[WARN] top-level entries of ${tf_mirror_dir}: $(ls -1 "${tf_mirror_dir}" 2>/dev/null | head -n 40 | tr '\n' ' ')"
        echo "[WARN] files matching *1.15* below ${tf_mirror_dir}: $(find "${tf_mirror_dir}" -maxdepth 3 -iname '*1.15*' 2>/dev/null | head -n 10 | tr '\n' ' ')"
        return 0
    fi
    if command -v md5sum >/dev/null 2>&1; then
        tf_actual_md5=$(md5sum "${tf_zip_mirror}" 2>/dev/null | awk '{print $1}' || true)
        if [ "${tf_actual_md5}" != "${tf_zip_md5}" ]; then
            echo "[WARN] ${tf_zip_mirror} does not match md5 ${tf_zip_md5} (actual: ${tf_actual_md5}), cmake will download ${tf_zip_name} from GitHub."
            return 0
        fi
    fi
    if mkdir -p "${tf_download_dir}" && cp -f "${tf_zip_mirror}" "${tf_download_dir}/${tf_zip_name}"; then
        echo "[INFO] Pre-placed ${tf_zip_mirror} to ${tf_download_dir}/${tf_zip_name} (md5 ${tf_zip_md5}), the GitHub download will be skipped."
    else
        echo "[WARN] Failed to pre-place ${tf_zip_name} to ${tf_download_dir}, cmake will download it from GitHub."
    fi
    return 0
}
prepare_tensorflow_zip

old_branches=("r1.5.0")
is_old_branch=false
for _old_branch in "${old_branches[@]}"; do
  if [ "${_old_branch}" = "${GIT_TARGET_BRANCH}" ]; then
    is_old_branch=true
    break
  fi
done
if [ "${is_old_branch}" = true ];then
  echo "The TF branch is ${GIT_TARGET_BRANCH}"
  LOG_DO sh scripts/build.sh -j${THREAD_NUMBER}
elif [[ "${task_name}" =~ ^Compile_Ascend_X86_TF(_ubuntu24)?$ ]]; then
  sh ${WORKSPACE}/install_tf_abi.sh
  LOG_DO sh scripts/build.sh -x -a
elif [ "${OS_TYPE}" = "ubuntu_aarch64" ];then
  echo "/home/jenkins/.local/bin/swig" | sh scripts/build.sh -c -j20
else
  echo "The TF branch is ${GIT_TARGET_BRANCH}"
  LOG_DO sh scripts/build.sh -c -j${THREAD_NUMBER}
fi
ret=$?
set -e

if [ $ret -ne 0 ]; then
    echo "Build failed with exit code $ret"
    exit $ret
fi
if [[ "${task_name}" == "Compile_Ascend_X86" ]]; then
    compile_package_name=$(ls "${WORKSPACE}/output" | grep -E '\.tar$' | head -n1)
    if [[ -z "${compile_package_name}" ]]; then
        echo "No .tar package found in output!"
        exit 1
    fi
    target_name="tfadapter_x86.tar"
    echo "Renaming package: ${compile_package_name} -> ${target_name}"
    mv "${WORKSPACE}/output/${compile_package_name}" "${WORKSPACE}/output/${target_name}"
fi
if [[ "${task_name}" == *ubuntu24* ]];then
    if [[ ! "${task_name}" =~ ^Compile_Ascend_X86_TF(_ubuntu24)?$ ]]; then
        compile_package_name=$(ls "${WORKSPACE}/output" | grep -E '\.tar$' | head -n1)
        if [[ -z "${compile_package_name}" ]]; then
            echo "No .tar package found in output!"
            exit 1
        fi
        target_name="${compile_package_name%.tar}_ubuntu24.tar"
        echo "Renaming package: ${compile_package_name} -> ${target_name}"
        mv "${WORKSPACE}/output/${compile_package_name}" "${WORKSPACE}/output/${target_name}"
    elif [[ "${task_name}" =~ ^Compile_Ascend_X86_TF(_ubuntu24)?$ ]]; then
        compile_package_name=$(ls "${WORKSPACE}/tf_adapter_2.x/build/dist/python/dist" | grep -E '\.whl$' | head -n1)
        if [[ -z "${compile_package_name}" ]]; then
            echo "No .whl package found in tf_adapter_2.x/build/dist/python/dist!"
            exit 1
        fi
        target_name="${compile_package_name%.whl}_ubuntu24.whl"
        echo "Renaming package: ${compile_package_name} -> ${target_name}"
        mv "${WORKSPACE}/tf_adapter_2.x/build/dist/python/dist/${compile_package_name}" "${WORKSPACE}/tf_adapter_2.x/build/dist/python/dist/${target_name}"
    fi

fi
exit 0
