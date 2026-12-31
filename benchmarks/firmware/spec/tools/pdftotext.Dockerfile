# Fixed text extractor for the DMTF PDF: pdftotext from a pinned base image and a pinned package version.
FROM ubuntu:26.04@sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd
RUN apt-get update && apt-get install -y --no-install-recommends poppler-utils=26.01.0-2ubuntu0.3 \
    && rm -rf /var/lib/apt/lists/*
ENTRYPOINT ["pdftotext", "-layout", "-", "-"]
