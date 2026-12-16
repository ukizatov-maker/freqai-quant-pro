FROM freqtradeorg/freqtrade:stable_freqai
COPY --chown=ftuser:ftuser config.json /freqtrade/config.json
COPY --chown=ftuser:ftuser user_data/strategies/ /freqtrade/user_data/strategies/
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CMD ["trade","--config","/freqtrade/config.json","--strategy","QuantAI","--freqaimodel","LightGBMRegressor"]
