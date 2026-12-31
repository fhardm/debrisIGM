#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
    printf 'Usage: %s [--dry-run] EXPERIMENT_OR_YAML_OR_DIRECTORY [ ... ]\n' "$0"
    printf 'Examples:\n'
    printf '  %s Satopanth/steady_state/params_steady.yaml experiment/Zmutt/test/params_steady_cliffs_threshold.yaml\n' "$0"
    printf '  %s --dry-run Satopanth/steady_state\n' "$0"
    printf '  nohup %s Satopanth/steady_state/params_steady.yaml experiment/Zmutt/test/params_steady_cliffs_threshold.yaml > /tmp/igm_series.nohup.log 2>&1 &\n' "$0"
    printf 'Inputs can be Hydra names, YAML files, or directories inside experiment/; directories are searched recursively.\n'
}

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
experiment_dir="$script_dir/experiment"
cd "$script_dir"

dry_run=false
if [[ "${1:-}" == "--dry-run" ]]; then
    dry_run=true
    shift
fi

if [[ $# -eq 0 ]]; then
    usage >&2
    exit 2
fi

if [[ -n "${IGM_RUN_BIN:-}" ]]; then
    igm_run_bin=$IGM_RUN_BIN
elif command -v igm_run >/dev/null 2>&1; then
    igm_run_bin=$(command -v igm_run)
elif [[ -x "$HOME/anaconda3/envs/igm-3.2/bin/igm_run" ]]; then
    igm_run_bin="$HOME/anaconda3/envs/igm-3.2/bin/igm_run"
else
    printf 'Error: igm_run was not found. Activate the IGM environment or set IGM_RUN_BIN.\n' >&2
    exit 127
fi

if [[ ! -x "$igm_run_bin" ]]; then
    printf 'Error: IGM_RUN_BIN is not executable: %s\n' "$igm_run_bin" >&2
    exit 127
fi

declare -A seen_experiments=()
experiment_list=()

add_experiment_file() {
    local path="$1"
    local relative
    path=$(realpath -- "$path")
    case "$path" in
        "$experiment_dir"/*) ;;
        *)
            printf 'Error: parameter file must be inside %s: %s\n' "$experiment_dir" "$path" >&2
            return 1
            ;;
    esac

    relative=${path#"$experiment_dir"/}
    relative=${relative%.yaml}
    relative=${relative%.yml}
    if [[ -z "${seen_experiments[$relative]:-}" ]]; then
        seen_experiments[$relative]=1
        experiment_list+=("$relative")
    fi
}

expand_experiment_input() {
    local input="$1"
    local path file
    local -a yaml_files=()
    input=${input#+experiment=}

    case "$input" in
        /*) path="$input" ;;
        experiment/*) path="$script_dir/$input" ;;
        *) path="$experiment_dir/$input" ;;
    esac

    if [[ ! -e "$path" && "$path" != *.yaml && "$path" != *.yml ]]; then
        if [[ -f "$path.yaml" ]]; then
            path="$path.yaml"
        elif [[ -f "$path.yml" ]]; then
            path="$path.yml"
        fi
    fi

    if [[ -d "$path" ]]; then
        path=$(realpath -- "$path")
        case "$path" in
            "$experiment_dir"|"$experiment_dir"/*) ;;
            *)
                printf 'Error: experiment directory must be inside %s: %s\n' "$experiment_dir" "$path" >&2
                return 1
                ;;
        esac
        mapfile -d '' -t yaml_files < <(find "$path" -type f \
            \( -name '*.yaml' -o -name '*.yml' \) -print0 | sort -z)
        if [[ ${#yaml_files[@]} -eq 0 ]]; then
            printf 'Error: no YAML parameter files found under: %s\n' "$input" >&2
            return 1
        fi
        for file in "${yaml_files[@]}"; do
            add_experiment_file "$file"
        done
        return
    fi

    if [[ ! -f "$path" ]]; then
        printf 'Error: parameter file or experiment directory not found: %s\n' "$input" >&2
        return 1
    fi
    add_experiment_file "$path"
}

run_stamp=$(date +%Y%m%d_%H%M%S)
log_root=${IGM_RUN_LOG_DIR:-"$script_dir/outputs/igm_run_series"}
log_dir="$log_root/$run_stamp"
mkdir -p -- "$log_dir"
batch_log="$log_dir/series.log"
run_number=0

for parameter_file in "$@"; do
    expand_experiment_input "$parameter_file"
done

if [[ ${#experiment_list[@]} -eq 0 ]]; then
    printf 'Error: no experiment YAML files were selected.\n' >&2
    exit 2
fi

for experiment in "${experiment_list[@]}"; do
    run_number=$((run_number + 1))
    safe_name=${experiment//\//_}
    run_log=$(printf '%s/%02d_%s.log' "$log_dir" "$run_number" "$safe_name")
    command=("$igm_run_bin" "+experiment=$experiment")

    printf '[%s] Starting %s\n' "$(date --iso-8601=seconds)" "$experiment" | tee -a "$batch_log"
    if [[ "$dry_run" == true ]]; then
        printf 'Would run:' | tee -a "$batch_log"
        printf ' %q' "${command[@]}" | tee -a "$batch_log"
        printf '\nLog: %s\n' "$run_log" | tee -a "$batch_log"
        continue
    fi

    if "${command[@]}" 2>&1 | tee "$run_log"; then
        printf '[%s] Completed %s\n' "$(date --iso-8601=seconds)" "$experiment" | tee -a "$batch_log"
    else
        status=$?
        printf '[%s] Failed %s (exit %s); stopping series.\n' \
            "$(date --iso-8601=seconds)" "$experiment" "$status" | tee -a "$batch_log"
        printf 'See log: %s\n' "$run_log" | tee -a "$batch_log"
        exit "$status"
    fi
done

printf '[%s] Series complete. Logs: %s\n' "$(date --iso-8601=seconds)" "$log_dir" | tee -a "$batch_log"
