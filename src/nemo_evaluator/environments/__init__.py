# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from nemo_evaluator.environments.base import EvalEnvironment, SeedResult, VerifyResult
from nemo_evaluator.environments.custom import benchmark, scorer
from nemo_evaluator.environments.registry import (
    BENCHMARK_DIR_ENTRY_POINT_GROUP,
    ENVIRONMENT_ENTRY_POINT_GROUP,
    discover_plugin_benchmark_dirs,
    get_environment,
    import_environment_modules,
    list_environments,
    register,
)

__all__ = [
    "EvalEnvironment",
    "SeedResult",
    "VerifyResult",
    "benchmark",
    "scorer",
    "register",
    "get_environment",
    "list_environments",
    # Plugin registration
    "import_environment_modules",
    "discover_plugin_benchmark_dirs",
    "ENVIRONMENT_ENTRY_POINT_GROUP",
    "BENCHMARK_DIR_ENTRY_POINT_GROUP",
]
