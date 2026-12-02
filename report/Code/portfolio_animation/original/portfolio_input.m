function [data,meta,key] = portfolio_input(cfg)
%PORTFOLIO_INPUT Load training metadata and fingerprint actual input bytes.
root=char(cfg.dataset_root);
if ~startsWith(root,'/')&&isempty(regexp(root,'^[A-Za-z]:[\\/]', 'once'))
    repo=fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
    root=fullfile(repo,root);
end
options=struct('paths',struct('dataset_root',string(root)), ...
    'output',struct('block_rows',cfg.block_rows));
[data,meta]=load_prepared_data(cfg.dataset,'train',options);
assert(numel(meta.symbols)==data.shape(2)&&cfg.n_assets<=data.shape(2), ...
    'portfolio:Assets','Prepared training data have fewer assets than requested or inconsistent metadata.');
assert(isempty(cfg.max_samples)||cfg.max_samples<=data.shape(1),'portfolio:Rows','Prepared training data have fewer rows than requested.');
assert(meta.return_kind=="simple_close_to_close"&&meta.target=="none", ...
    'portfolio:Returns','Expected simple stock returns without a supervised target.');
% Only training input bytes are read or hashed; dates and symbols are in the manifest.
names=["manifest.json","returns_train.f64","valid_train.u8"];
hashes=struct;
for name=names
    file=fullfile(data.directory,name);
    hashes.(matlab.lang.makeValidName(name))=portfolio_file_hash(file);
end
here=fileparts(mfilename('fullpath')); implementation=struct;
for name=["portfolio_input","portfolio_prepare_model","portfolio_reduction"]
    implementation.(name)=portfolio_file_hash(fullfile(here,name+".m"));
end
key=struct('algorithm',"osqp_huge_stock_market_factor_portfolio_v1", ...
    'dataset',cfg.dataset,'return_horizon',cfg.return_horizon, ...
    'n_assets',cfg.n_assets,'n_factors',cfg.n_factors,'max_samples',cfg.max_samples,'gamma',cfg.gamma, ...
    'asset_selection',cfg.asset_selection,'missing_policy',cfg.missing_policy, ...
    'return_transform',cfg.return_transform,'covariance_normalization',cfg.covariance_normalization, ...
    'budget',cfg.budget,'input_hashes',hashes, ...
    'model_implementation',implementation);
end
