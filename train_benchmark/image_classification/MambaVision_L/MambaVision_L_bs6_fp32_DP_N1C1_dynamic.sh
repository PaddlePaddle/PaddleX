#!/usr/bin/env bash
export model_item=MambaVision_L
export model_type=dynamic
export batch_size=6
source "$(dirname "${BASH_SOURCE[0]}")/../mambavision_train.inc"
