file=$1
dir=${file%/*}
np=16
echo "Exporting to '$dir'"

for ((r = 0; r < np; r++)); do
    grep "\[Rank ${r}\]" "$file" > "${dir}/rank_${r}.log" 2>/dev/null || true
    echo "  Logs: ${dir}/rank_*.log"
done