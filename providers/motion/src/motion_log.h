// SPDX-License-Identifier: MIT-0
// The only place the motion provider touches core's logging API.
#pragma once

#include "refrakt/log.h"

#define MLOG_INFO(...) ::refrakt::log(::refrakt::Level::Info, __VA_ARGS__)
#define MLOG_WARN(...) ::refrakt::log(::refrakt::Level::Warn, __VA_ARGS__)
#define MLOG_ERR(...) ::refrakt::log(::refrakt::Level::Error, __VA_ARGS__)
