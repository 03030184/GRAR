#!/usr/bin/env bash
set -e
TN=$HOME/fabric-samples/test-network
U=$TN/organizations/peerOrganizations/org1.example.com/users/User1@org1.example.com/msp/signcerts/User1@org1.example.com-cert.pem
CA=$TN/organizations/peerOrganizations/org1.example.com/ca/ca.org1.example.com-cert.pem
KEY=$TN/organizations/peerOrganizations/org1.example.com/ca/priv_sk
D=/tmp/org1_ca
SERIAL=$(openssl x509 -in "$U" -noout -serial | cut -d= -f2)
SUBJECT=$(openssl x509 -in "$U" -noout -subject -nameopt compat | sed 's/^subject=//')
rm -rf "$D"; mkdir -p "$D/newcerts"
printf '01\n' > "$D/serial"
printf '01\n' > "$D/crlnumber"
printf 'V\t360506122400Z\t\t%s\tunknown\t%s\n' "$SERIAL" "$SUBJECT" > "$D/index.txt"
cat > "$D/openssl.cnf" <<EOF
[ca]
default_ca = CA_default
[CA_default]
dir = $D
database = \$dir/index.txt
new_certs_dir = \$dir/newcerts
certificate = $CA
private_key = $KEY
serial = \$dir/serial
crlnumber = \$dir/crlnumber
default_md = sha256
default_crl_days = 30
crl_extensions = crl_ext
policy = policy_any
[policy_any]
commonName = optional
[crl_ext]
authorityKeyIdentifier = keyid:always
EOF
openssl ca -config "$D/openssl.cnf" -revoke "$U" -batch
openssl ca -config "$D/openssl.cnf" -gencrl -out "$D/crl.pem" -batch
openssl crl -in "$D/crl.pem" -noout -text | head -25
