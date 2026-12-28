# Run only from the deployed project. Inputs are the registered developmental arms.
source src/v04env.sh
for ((n=0;n<650;n++));do
    if compgen -G "logs/v53b_lane?.error" >/dev/null; then echo "Lane ended early"; exit 2;fi
    if [[ $(find logs -maxdepth 1 -name 'v53b_dev_Develop_*.exit' |wc -l) == 20 ]];then break;fi
    sleep 5
done
python -B -m unittest test_verifier55 test_recovery55 test_audit55
python -B src/audit55.py --split dev
python -B src/adapt55.py
echo "DEVELOPMENT_COMPLETE"
