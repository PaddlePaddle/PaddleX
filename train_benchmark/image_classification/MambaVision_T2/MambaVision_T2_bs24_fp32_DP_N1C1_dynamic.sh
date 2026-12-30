#!/usr/bin/env bash
export model_item=MambaVision_T2
export model_type=dynamic
export batch_size=24
source "$(dirname "${BASH_SOURCE[0]}")/../mambavision_train.inc"
