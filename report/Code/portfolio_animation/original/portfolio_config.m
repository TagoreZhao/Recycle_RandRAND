function cfg = portfolio_config(overrides)
%PORTFOLIO_CONFIG OSQP Appendix A.4 portfolio, capture, and selected LS replay.
% All editable choices live here; dimensions are never silently reduced.
paths = src.config();
cfg = struct;
%% 01 Observed returns, exact budget reduction, and ridge
cfg.dataset_root = paths.dataset_root;
cfg.dataset = "huge_stock_market";
cfg.return_horizon = "daily_close_to_close";
cfg.n_assets = 512;
cfg.n_factors = 64;
cfg.max_samples = []; % All complete training observations; an override selects a prefix.
cfg.asset_selection = "valid_training_count";
cfg.missing_policy = "complete_rows";
cfg.return_transform = "identity";
cfg.covariance_normalization = "m_minus_one";
cfg.budget = 1;
cfg.gamma = 1; % OSQP Appendix A.4; no financial ridge penalty.
cfg.admm_max_iterations = 4000;
cfg.admm_eps_abs = 1e-5;
cfg.admm_eps_rel = 1e-5;
cfg.admm_sigma = 1e-6;
cfg.admm_alpha = 1.6;
cfg.admm_rho_initial = 0.1;
cfg.admm_equality_multiplier = 1000;
cfg.admm_adaptive_rho = true;
cfg.admm_adapt_until = 1000;
cfg.admm_rho_min = 1e-6;
cfg.admm_rho_max = 1e6;
cfg.admm_adaptive_tolerance = 5;
cfg.admm_adaptive_fraction = 0.4;
cfg.scaling_iterations = 10;
cfg.benchmark_system_ids = "all";
cfg.seed = 1234567891; % Sketches/probes only; the data transform is deterministic.
cfg.block_rows = 1024;
cfg.block_features = 64; % Budget-neutral coordinate blocks, not random features.

%% 02 Independent stages and checkpoint reuse
cfg.stage = "admm";
registry=portfolio_methods();
cfg.methods = registry.ids;
cfg.output_folder = string(fullfile(fileparts(mfilename('fullpath')), ...
    'output','osqp_daily_assets512_factors64_l32_v1'));
cfg.rebuild = false;
cfg.full_spectra = true;

%% 03 Original-system restarted LSQR controls
cfg.max_iterations = 200;
cfg.metric_frequency = 1;
cfg.convergence_metric = "karlson_walden_backward_error_estimate";
cfg.stagnation_metric = cfg.convergence_metric;
cfg.convergence_tolerance = 100*(eps/2);
cfg.stagnation_tolerance = 0.9999;
cfg.max_restarts = Inf;
cfg.residual_gap_tolerance = 1e-4;

%% 04 convergence_spectrum methods with native automatic stabilization
cfg.l = 32;
cfg.GaussianOmega_description = "Gaussian orthonormal columns";
cfg.GaussianXt_description = "Gaussian N(0,1/l)";
cfg.c_randrand_nu = [];
cfg.nystrom_nu = [];
cfg.nystrom_shift = 0; % Retained compatibility field; nonzero shifts are rejected.
cfg.tau_ls = [];
cfg.tau_explicit = []; % Compatibility alias for tau_ls.
cfg.tau_power_iterations = 50;
% Additional residual passes; 0 preserves the existing action.
cfg.basisless_reorth_U = 0;
cfg.basisless_reorth_V = 1; % plotting/convergence_spectrum, Algorithm 4.
cfg.gaussian_scale = 1;
cfg.tau_implicit = [];
cfg.SJLTLeft_rows = 128;
cfg.SJLTRight_rows = 64;
cfg.sjlt_nnz_per_column = 6;
cfg.full_orth_U = true;
cfg.full_orth_V = false;
cfg.U_terms = 1;
cfg.t = 1; % V_terms=2, matching syn.
cfg.projector_solver = "neumann";

%% 05 Numerical diagnostics and plot presentation
cfg.diagnostic_tolerance = 1e-8;
cfg.diagnostic_max_iterations = 300;
cfg.plots = true;
cfg.plot_resolution = 140;
cfg.plot_max_iterations = 200;
cfg.plot_font_size = 12;
cfg.plot_line_width = 1.5;
cfg.plot_method_colors = [0.2,0.2,0.2;0.466,0.674,0.188;0.494,0.184,0.556; ...
    0,0.447,0.741;0.850,0.325,0.098;0.929,0.694,0.125];

%% 06 Resources (GiB for memory; seconds for polling)
cfg.threads = 4;
cfg.cache_matrix = true;
cfg.reference_block_rows = 2048;
cfg.report_plot_batch_size = 20; % Fresh sequential workers bound graphics memory.
cfg.memory_max_gib = 4;
cfg.memory_launch_reserve_gib = 2.5;
cfg.memory_min_worker_gib = 1;
cfg.memory_stop_available_gib = 2;
cfg.memory_poll_seconds = 0.5;
cfg.memory_swap_gib = 0;

if nargin>0
    assert(isstruct(overrides)&&isscalar(overrides),'portfolio:InvalidConfig', ...
        'Overrides must be a scalar struct.');
    for key=string(fieldnames(overrides))'
        assert(isfield(cfg,key),'portfolio:UnknownConfigField','Unknown setting: %s',key);
        cfg.(key)=overrides.(key);
    end
end
if nargin==0, overrides=struct; end
cfg=src.benchmark.configure(cfg,overrides);
cfg.method_labels=registry.labels; cfg.method_groups=registry.groups; cfg.method_families=registry.families;
cfg.stage=reshape(string(cfg.stage),1,[]);
cfg.methods=reshape(string(cfg.methods),1,[]);
assert(~isempty(cfg.stage)&&all(ismember(cfg.stage, ...
    ["prepare","admm","construct","reference","diagnose","solve","report"])), ...
    'portfolio:Stage','Select a non-evaluation stage.');
supported=registry.ids;
assert(~isempty(cfg.methods)&&numel(unique(cfg.methods))==numel(cfg.methods)&& ...
    all(ismember(cfg.methods,supported)),'portfolio:Methods','Select distinct supported methods.');
for key=["dataset","return_horizon","asset_selection","missing_policy","return_transform", ...
        "covariance_normalization","projector_solver","convergence_metric","stagnation_metric", ...
        "GaussianOmega_description","GaussianXt_description","dataset_root","output_folder"]
    cfg.(key)=string(cfg.(key));
    assert(isscalar(cfg.(key))&&strlength(cfg.(key))>0,'portfolio:Config','%s must be scalar text.',key);
end
assert(cfg.dataset=="huge_stock_market"&&cfg.return_horizon=="daily_close_to_close", ...
    'portfolio:Dataset','Use the prepared Huge Stock Market daily returns.');
assert(cfg.asset_selection=="valid_training_count"&&cfg.missing_policy=="complete_rows"&& ...
    cfg.return_transform=="identity"&&cfg.covariance_normalization=="m_minus_one"&&cfg.budget==1, ...
    'portfolio:Formulation','Use complete rows, simple returns, sample covariance, and budget=1.');
for key=["n_assets","n_factors","block_rows","block_features","l","SJLTLeft_rows", ...
        "SJLTRight_rows","sjlt_nnz_per_column","U_terms","threads","reference_block_rows", ...
        "max_iterations","metric_frequency","diagnostic_max_iterations","plot_resolution", ...
        "report_plot_batch_size"]
    validateattributes(cfg.(key),{'numeric'},{'real','scalar','integer','positive','finite'});
end
if ~isempty(cfg.max_samples)
    validateattributes(cfg.max_samples,{'numeric'},{'real','scalar','integer','positive','finite'});
end
assert(cfg.n_assets>=2&&cfg.n_factors<cfg.n_assets&&cfg.l<cfg.n_assets+cfg.n_factors, ...
    'portfolio:Dimensions','Require factors < assets and sketch rank < expanded variable count.');
for key=["admm_max_iterations"]
    validateattributes(cfg.(key),{'numeric'},{'real','scalar','integer','positive','finite'});
end
for key=["admm_adapt_until","scaling_iterations"]
    validateattributes(cfg.(key),{'numeric'},{'real','scalar','integer','nonnegative','finite'});
end
for key=["admm_eps_abs","admm_eps_rel","admm_sigma","admm_rho_initial", ...
        "admm_equality_multiplier","admm_rho_min","admm_rho_max", ...
        "admm_adaptive_tolerance","admm_adaptive_fraction"]
    validateattributes(cfg.(key),{'numeric'},{'real','scalar','positive','finite'});
end
validateattributes(cfg.admm_alpha,{'numeric'},{'real','scalar','>',0,'<',2});
assert(cfg.admm_rho_min<=cfg.admm_rho_initial&&cfg.admm_rho_initial<=cfg.admm_rho_max&& ...
    cfg.admm_adaptive_tolerance>1,'portfolio:ADMMConfig','Invalid penalty bounds or acceptance factor.');
if ischar(cfg.benchmark_system_ids)||isstring(cfg.benchmark_system_ids)
    assert(isscalar(string(cfg.benchmark_system_ids))&&string(cfg.benchmark_system_ids)=="all", ...
        'portfolio:SystemSelection','Use "all" or distinct positive system IDs.');
    cfg.benchmark_system_ids="all";
else
    validateattributes(cfg.benchmark_system_ids,{'numeric'},{'vector','real','integer','positive','finite','nonempty'});
    cfg.benchmark_system_ids=reshape(cfg.benchmark_system_ids,1,[]);
    assert(numel(unique(cfg.benchmark_system_ids))==numel(cfg.benchmark_system_ids), ...
        'portfolio:SystemSelection','System IDs must be distinct.');
end
assert(cfg.SJLTLeft_rows>=cfg.l&&cfg.SJLTRight_rows>=cfg.l&& ...
    cfg.sjlt_nnz_per_column<=min(cfg.SJLTLeft_rows,cfg.SJLTRight_rows), ...
    'portfolio:Dimensions','SJLT rows must support rank and sparsity.');
validateattributes(cfg.seed,{'numeric'},{'real','scalar','integer','nonnegative','<',2^32-110000});
validateattributes(cfg.t,{'numeric'},{'real','scalar','integer','nonnegative','finite'});
for key=["gamma","convergence_tolerance","residual_gap_tolerance","diagnostic_tolerance", ...
        "plot_font_size","plot_line_width","memory_max_gib","memory_launch_reserve_gib", ...
        "memory_min_worker_gib","memory_stop_available_gib","memory_poll_seconds"]
    validateattributes(cfg.(key),{'numeric'},{'real','scalar','positive','finite'});
end
validateattributes(cfg.nystrom_shift,{'numeric'},{'real','scalar','nonnegative','finite'});
validateattributes(cfg.stagnation_tolerance,{'numeric'},{'real','scalar','positive','<=',1});
assert(isscalar(cfg.max_restarts)&&isreal(cfg.max_restarts)&&cfg.max_restarts>=0&& ...
    (cfg.max_restarts==Inf||cfg.max_restarts==fix(cfg.max_restarts)), ...
    'portfolio:Restarts','max_restarts must be a nonnegative integer or Inf.');
assert(cfg.convergence_metric=="karlson_walden_backward_error_estimate"&& ...
    cfg.stagnation_metric==cfg.convergence_metric&&cfg.projector_solver=="neumann", ...
    'portfolio:Config','Preserve original-system KW controls and the existing Neumann projector.');
for key=["c_randrand_nu","nystrom_nu","tau_explicit","tau_implicit"]
    if ~isempty(cfg.(key))
        validateattributes(cfg.(key),{'numeric'},{'real','scalar','nonnegative','finite'});
        if startsWith(key,"tau"), assert(cfg.(key)>0,'portfolio:Tau','Tau must be positive.'); end
    end
end
for key=["rebuild","full_spectra","plots","full_orth_U","full_orth_V","cache_matrix","admm_adaptive_rho"]
    validateattributes(cfg.(key),{'logical','numeric'},{'real','scalar','finite','binary'});
    cfg.(key)=logical(cfg.(key));
end
if ~isempty(cfg.plot_max_iterations)
    validateattributes(cfg.plot_max_iterations,{'numeric'},{'real','scalar','integer','positive','finite'});
end
validateattributes(cfg.plot_method_colors,{'numeric'},{'real','size',[6,3],'finite','>=',0,'<=',1});
assert(cfg.memory_swap_gib==0,'portfolio:MemoryConfig','Monitored workers must not use swap.');
assert(cfg.memory_max_gib>=cfg.memory_min_worker_gib&& ...
    cfg.memory_launch_reserve_gib>cfg.memory_stop_available_gib,'portfolio:MemoryConfig', ...
    'The cap must support the minimum worker budget; launch reserve must exceed stop reserve.');
% mu and newton_delta are derived per captured operator, never a financial penalty.
cfg.q=0;
cfg.V_terms=cfg.t+1;
end
