# Keep the original and extra sets separate and train before the evaluation gate.
source src/v04env.sh
for ((n=0;n<690;n++));do
    if compgen -G "logs/v53w_lane?.error" >/dev/null; then echo "Early error";exit 2;fi
    if [[ $(find logs -maxdepth 1 -name 'v53w_dev_Develop_*.exit' |wc -l) == 20 ]];then break;fi
    sleep 5
done
test "$(cat logs/v53b_fit.exit)" = 0
python -B src/adapt55.py --augmented
echo "AUGMENTATION_COMPLETE"
