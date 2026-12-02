function Phi = eval_cosine_modes_3d(p, kvec, bbox)
%EVAL_COSINE_MODES_3D  Evaluate 3D cosine KL modes on a mapped bounding box.
%   Phi = eval_cosine_modes_3d(p, kvec, bbox)
%
%   Computes tensor-product cosine eigenfunctions:
%     Phi_m(x,y,z) = cos(pi*kx*xhat) * cos(pi*ky*yhat) * cos(pi*kz*zhat)
%   where (xhat,yhat,zhat) are affine-mapped coordinates on [0,1]^3.
%
%   Inputs:
%     p    - N x 3 node coordinates
%     kvec - K x 3 wavenumber triples (kx, ky, kz)
%     bbox - [xmin xmax ymin ymax zmin zmax] (default [-2 2 -2 2 -2 2])
%
%   Output:
%     Phi - N x K matrix of mode evaluations

if nargin < 3, bbox = [-2 2 -2 2 -2 2]; end

x = p(:,1); y = p(:,2); z = p(:,3);

xhat = (x - bbox(1)) / (bbox(2) - bbox(1));
yhat = (y - bbox(3)) / (bbox(4) - bbox(3));
zhat = (z - bbox(5)) / (bbox(6) - bbox(5));

K = size(kvec, 1);
Phi = zeros(numel(x), K);
for m = 1:K
    kx = kvec(m,1); ky = kvec(m,2); kz = kvec(m,3);
    Phi(:,m) = cos(pi*kx*xhat) .* cos(pi*ky*yhat) .* cos(pi*kz*zhat);
end
end
