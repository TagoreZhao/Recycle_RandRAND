function id=portfolio_hash(value)
%PORTFOLIO_HASH SHA-256 identity for a JSON-serializable input key.
digest=java.security.MessageDigest.getInstance('SHA-256');
digest.update(typecast(unicode2native(jsonencode(value),'UTF-8'),'int8'));
id=string(lower(reshape(dec2hex(typecast(digest.digest(),'uint8'),2)',1,[])));
end
