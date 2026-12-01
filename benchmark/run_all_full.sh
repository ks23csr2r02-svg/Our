# source ~/.zshrc
# conda activate logevaluate

cd evaluation
for technique in OUR
do
    echo ${technique}
    python ${technique}_eval.py -full -otc
done
