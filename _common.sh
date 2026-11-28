# Shared by the launchers. Not meant to be run directly.
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    echo "The Python environment is missing. Run ./1_setup.sh first."; exit 1
fi

# run_mode MODE [--background] [extra run_study.py options]
run_mode() {
    local mode="$1"; shift
    local background=0 args=()
    for a in "$@"; do
        if [ "$a" = "--background" ]; then background=1; else args+=("$a"); fi
    done
    # Keep the laptop from suspending while the study runs (systemd-inhibit ships with Debian's systemd).
    local inhibit=()
    if command -v systemd-inhibit >/dev/null 2>&1 && \
       systemd-inhibit --what=sleep:idle:handle-lid-switch --mode=block true >/dev/null 2>&1; then
        inhibit=(systemd-inhibit --what=sleep:idle:handle-lid-switch --who="LV AI Twin study" \
                 --why="final study run in progress" --mode=block)
    fi
    if [ ${#inhibit[@]} -eq 0 ]; then
        echo "Note: could not block sleep automatically. Set Power settings to 'never suspend' while the study runs."
    fi
    local cmd=(.venv/bin/python run_study.py "$mode" "${args[@]}")
    if [ "$background" = 1 ]; then
        local log="run_study_${mode}.out"
        nohup "${inhibit[@]}" "${cmd[@]}" > "$log" 2>&1 < /dev/null &
        echo "Started in the background (process $!). You can close this terminal."
        echo "Follow progress with:   tail -f $log"
        echo "Stop it with:           kill $!     (then ./4_resume.sh $mode to continue later)"
    else
        "${inhibit[@]}" "${cmd[@]}"
    fi
}
