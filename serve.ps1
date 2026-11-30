# Local preview. Everything installed or cached stays under .local\ in this folder.
#   .\serve.ps1          install missing gems, then serve http://localhost:4000
#   .\serve.ps1 build    install missing gems, then build into _site\
param([ValidateSet('serve', 'build')][string]$Mode = 'serve')
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$local = Join-Path $PSScriptRoot '.local'
$dirs = @{
    HOME = 'home'; GEM_HOME = 'gems'; GEM_SPEC_CACHE = 'gem-specs'
    BUNDLE_PATH = 'bundle'; BUNDLE_USER_HOME = 'bundle-home'; BUNDLE_APP_CONFIG = 'bundle-config'
    XDG_CACHE_HOME = 'cache'; XDG_DATA_HOME = 'data'; TEMP = 'tmp'; TMP = 'tmp'
}
foreach ($name in $dirs.Keys) {
    $path = Join-Path $local $dirs[$name]
    New-Item -ItemType Directory -Force $path | Out-Null
    Set-Item "env:$name" $path
}
bundle install
if ($LASTEXITCODE) { exit $LASTEXITCODE }
if ($Mode -eq 'build') { bundle exec jekyll build } else { bundle exec jekyll serve --livereload }
exit $LASTEXITCODE
