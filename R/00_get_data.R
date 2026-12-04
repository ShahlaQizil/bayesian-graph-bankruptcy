# Download the Taiwanese Bankruptcy Prediction dataset (UCI id 572, CC BY 4.0)
# and check that the file is the version this analysis was run on.
#
# Liang, D., Lu, C.-C., Tsai, C.-F., & Shih, G.-A. (2016). Financial ratios and
# corporate governance indicators in bankruptcy prediction: A comprehensive study.
# European Journal of Operational Research, 252(2), 561-572.

url      <- "https://archive.ics.uci.edu/static/public/572/taiwanese+bankruptcy+prediction.zip"
expected <- "67bf2e7c75490f7ad3f76bbce57d49cdc25967cdab607527b94f944863fa14d8"
dir.create("data", showWarnings = FALSE)
dest <- file.path("data", "data.csv")

if (!file.exists(dest)) {
  zip <- tempfile(fileext = ".zip")
  download.file(url, zip, mode = "wb")
  unzip(zip, files = "data.csv", exdir = "data")
}

sha256 <- function(path) {
  out <- if (.Platform$OS.type == "windows") {
    system2("certutil", c("-hashfile", shQuote(path), "SHA256"), stdout = TRUE)[2]
  } else {
    strsplit(system2("sha256sum", shQuote(path), stdout = TRUE), " ")[[1]][1]
  }
  tolower(gsub(" ", "", out))
}
got <- sha256(dest)
if (!identical(got, expected)) stop("SHA-256 mismatch: got ", got)
cat("data/data.csv OK (sha256 ", got, ")\n", sep = "")
