function key=portfolio_sketch_key(cfg)
%PORTFOLIO_SKETCH_KEY Gaussian-only six-method layout, including native Newton draw.
key=src.benchmark.sketch_key(cfg); key.portfolio_layout="convergence_spectrum_six_v1";
end
