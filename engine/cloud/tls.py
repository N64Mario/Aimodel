"""A fresh certificate per cloud session, for the direct connection to the pod.

The app makes it, passes it (with its key) to the pod in env vars over Runpod's HTTPS API, and
trusts only that certificate when it connects straight to the pod's public IP. Nobody else
has the key, so nobody in between can read or change the video, voice or files.
"""

from __future__ import annotations

import datetime as dt
import ssl
from pathlib import Path


def make_cert(days: int = 2) -> tuple[str, str]:
    """(certificate PEM, private key PEM)."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "AI Presenter cloud worker")])
    now = dt.datetime.now(dt.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=10))
        .not_valid_after(now + dt.timedelta(days=days))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    cert_pem = cert.public_bytes(serialization.Encoding.PEM).decode()
    key_pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    return cert_pem, key_pem


def client_context(cert_pem: str) -> ssl.SSLContext:
    """Trusts only ``cert_pem`` (the pod has no name, only an IP: the pin is the check)."""
    ctx = ssl.create_default_context(cadata=cert_pem)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


def server_context(cert_pem: str, key_pem: str, folder: Path) -> ssl.SSLContext:
    folder.mkdir(parents=True, exist_ok=True)
    cert_file, key_file = folder / "direct.crt", folder / "direct.key"
    cert_file.write_text(cert_pem)
    key_file.write_text(key_pem)
    key_file.chmod(0o600)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(cert_file, key_file)
    return ctx
