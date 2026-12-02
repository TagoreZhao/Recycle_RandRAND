function s=portfolio_build_sketches(Aop,m,n,cfg)
%PORTFOLIO_BUILD_SKETCHES One Gaussian right basis; separate native Newton input.
saved_rng=rng; cleanup=onCleanup(@() rng(saved_rng)); l=cfg.l;
cost=table('Size',[0,6],'VariableTypes',["string","string","double","double","double","double"], ...
    'VariableNames',{'name','group','seconds','A_GEMVs','At_GEMVs','QR_flops'});
tick=tic; s.GaussianZ=cfg.gaussian_scale*src.sketch.gaussian_matrix(n,l,cfg.seed+60000);
cost(end+1,:)={"GaussianZ draw","gaussian",toc(tick),0,0,0};
tick=tic; s.GaussianXt=cfg.gaussian_scale*src.sketch.gaussian_matrix(m,l,cfg.seed+60001);
cost(end+1,:)={"GaussianXt draw","Newton",toc(tick),0,0,0};
tick=tic; s.AtGaussianXt=Aop(s.GaussianXt,'transp');
cost(end+1,:)={"A'*GaussianXt","Newton",toc(tick),0,l,0};
tick=tic; rng(cfg.seed+60005); s.Theta_V=src.sketch.sjlt(cfg.SJLTLeft_rows,m+n,cfg.sjlt_nnz_per_column);
cost(end+1,:)={"Theta_V draw","basisless",toc(tick),0,0,0};
tick=tic; rng(cfg.seed+60006); s.Theta_U=src.sketch.sjlt(cfg.SJLTRight_rows,n,cfg.sjlt_nnz_per_column);
cost(end+1,:)={"Theta_U draw","basisless",toc(tick),0,0,0};
tick=tic; [Omega,~]=qr(s.GaussianZ,0);
cost(end+1,:)={"Omega_gaussian thin QR","gaussian",toc(tick),0,0,2*n*l^2-2*l^3/3};
tick=tic; AOmega=Aop(Omega,'notransp');
cost(end+1,:)={"A*Omega_gaussian","gaussian",toc(tick),l,0,0};
tick=tic; HOmega=Aop(AOmega,'transp');
cost(end+1,:)={"A'*A*Omega_gaussian","gaussian",toc(tick),0,l,0};
tick=tic; GOmega=[AOmega;sqrt(cfg.mu)*Omega]; [~,RV0]=qr(s.Theta_V*GOmega,0);
cost(end+1,:)={"Theta_V*G*Omega_gaussian and thin QR","basisless",toc(tick),0,0,2*cfg.SJLTLeft_rows*l^2-2*l^3/3};
s.groups.gaussian=struct('Omega',Omega,'AOmega',AOmega,'HOmega',HOmega,'GOmega',GOmega,'RV0',RV0);
registry=portfolio_methods(); consumers=strjoin(registry.ids(registry.groups=="gaussian"),"; ");
s.derived_inventory=table("Omega_gaussian",n,l,"qf(GaussianZ)",consumers, ...
    'VariableNames',{'name','rows','columns','formula','consumer'});
s.sketch_inventory=table(["GaussianZ";"GaussianXt";"Theta_V";"Theta_U"], ...
    [n;m;cfg.SJLTLeft_rows;cfg.SJLTRight_rows],[l;l;m+n;n],cfg.seed+[60000;60001;60005;60006], ...
    [repmat("Gaussian",2,1);repmat("SJLT",2,1)], ...
    [consumers;"newton";"lsrand_basisless";"lsrand_basisless"], ...
    ["shared Gaussian right basis";"native Newton input";"augmented-left auxiliary";"right auxiliary"], ...
    'VariableNames',{'name','rows','columns','seed','distribution','consumer','purpose'});
s.random_inventory=table(["GaussianZ";"GaussianXt";"Theta_V";"Theta_U";"setup probes";"diagnostic probes"], ...
    [60000;60001;60005;60006;100000;110000],'VariableNames',{'draw','offset'});
s.random_inventory.seed=cfg.seed+s.random_inventory.offset; s.shared_construction_cost=cost; s.lambda=cfg.mu;
end
