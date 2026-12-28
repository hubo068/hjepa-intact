# Record non-commanded events; never train on scored test events.
source src/v04env.sh
for ((n=0;n<360;n++));do
    if test -s logs/v53b_fit.exit; then break;fi
    sleep 5
done
test "$(cat logs/v53b_fit.exit)" = 0
python -B src/events55.py
python -B src/film55.py
echo "DEVELOPMENT_ASSETS_READY"
