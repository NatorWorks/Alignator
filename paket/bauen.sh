#!/bin/bash
# Baut die fertigen Pakete von Alignator. Aufruf auf einem 64-Bit-Linux:
#   bash paket/bauen.sh appimage        nur AppImage
#   bash paket/bauen.sh deb rpm         Debian/Ubuntu/Mint und Fedora
#   bash paket/bauen.sh flatpak         eigenständiges Flatpak-Paket
#   bash paket/bauen.sh windows         Setup.exe für 32 und 64 Bit
#   bash paket/bauen.sh alles
# Benötigt: python3 mit pip, curl, gcc, patchelf, squashfs-tools; für deb dpkg, für rpm
# rpm-build, für Windows nsis und mingw-w64 (beide Architekturen), für 32 Bit gcc-multilib.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${ROOT:?}/bau"; OUT="${ROOT:?}/fertig"
VERSION="$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$ROOT/alignator/__init__.py")"
FLATPAK_ID=io.github.saschapape.Alignator  # an das eigene GitHub-Konto anpassen
PBS_TAG=20261215; PY=3.13.18; PYTAG=3.13
BASE="https://github.com/astral-sh/python-build-standalone/releases/download/$PBS_TAG"
SHA_LINUX=ff74eb4cbfedf13968cb04545b4626bbcd1c05bf976f7dbaa625cb5143ef44b7
SHA_WIN32=11d7d3466da93ecad087bf3a4ea53d3038d28a80a211f7e922526c99300e697b
SHA_WIN=8eeb270d51cc9cd544cb6c314719f170b251859b61016ec7915494d016ef5932
mkdir -p "$WORK/downloads" "$OUT"
[ $# -gt 0 ] || set -- appimage
[ "$1" != alles ] || set -- appimage deb rpm flatpak windows
need() { command -v "$1" >/dev/null || { echo "Fehlt: $1 (Paket $2 installieren)"; exit 1; }; }
need curl curl; need python3 python3

python_holen() { # Plattform, Prüfsumme, Ziel
    local f="$WORK/downloads/cpython-$1.tar.gz"
    [ -f "$f" ] || curl -fL -o "$f" "$BASE/cpython-$PY%2B$PBS_TAG-$1-install_only_stripped.tar.gz"
    echo "$2  $f" | sha256sum -c --quiet
    mkdir -p "$3"; tar -xzf "$f" -C "$3"
}

pakete() { # Ziel-site-packages, Paketliste, Plattform-Kennungen …
    local target="$1" liste="$2"; shift 2
    local args=(); for p in "$@"; do args+=(--platform "$p"); done
    python3 -m pip install -q --disable-pip-version-check --root-user-action=ignore --no-compile \
        --only-binary=:all: --python-version $PYTAG --implementation cp "${args[@]}" \
        --target "$target" --upgrade -r "$ROOT/$liste" 2>&1 | grep -v "dependency\|which is incompatible" || true
    [ -d "$target/cv2" ] && [ -d "$target/numpy" ] || { echo "Python-Pakete konnten nicht geladen werden."; exit 1; }
    rm -rf "${target:?}/bin" "${target:?}/alignator"
    cp -r "$ROOT/alignator" "$target/"
    find "${target:?}" -name '*.pyc' -delete
    # nicht benutzte Qt- und numpy-Teile weglassen
    local q="$target/PySide6" d
    [ -d "$q" ] || return 0
    for d in qml translations resources metatypes include typesystems glue doc support scripts \
             examples lib Qt/qml Qt/translations Qt/resources Qt/metatypes Qt/libexec; do
        rm -rf "${q:?}/${d:?}"
    done
    find "${q:?}" -name '*.pyi' -delete
}

TRIM_PY="test idlelib tkinter turtledemo ensurepip lib2to3 site-packages/pip"

linux_baum() { # einmal für AppImage, deb und rpm
    [ ! -f "$WORK/linux.fertig" ] || return 0
    need cc gcc; need patchelf patchelf
    sh "$ROOT/native/bauen.sh"; bash "$ROOT/native/libraw_bauen.sh" "$WORK/libraw" linux64
    rm -rf "${WORK:?}/linux"; python_holen x86_64-unknown-linux-gnu $SHA_LINUX "$WORK/linux"
    local app="$WORK/linux" d f n
    local lib="$app/python/lib/python$PYTAG"; local sp="$lib/site-packages"
    for d in $TRIM_PY; do rm -rf "${lib:?}/${d:?}"; done
    rm -rf "${app:?}/python/include" "${app:?}/python/share" "${app:?}/python/lib/pkgconfig"
    find "${app:?}/python/lib" -maxdepth 1 \( -name 'tcl*' -o -name 'tk*' -o -name 'itcl*' \
        -o -name 'thread*' -o -name 'libtcl*' -o -name 'libtk*' \) -exec rm -rf {} +
    find "${lib:?}/lib-dynload" -name '_tkinter*' -delete
    pakete "$sp" requirements.txt manylinux_2_34_x86_64 manylinux_2_31_x86_64 manylinux_2_28_x86_64 \
        manylinux_2_27_x86_64 manylinux_2_17_x86_64 manylinux2014_x86_64
    find "${sp:?}/alignator/native" -type f ! -name kern64.so ! -name libraw64.so -delete
    local q="$sp/PySide6"
    # behalten werden Core, Gui, Widgets und die Anbindung an X11/Wayland
    find "${q:?}" -maxdepth 1 -name 'Qt*.abi3.so' ! -name QtCore.abi3.so ! -name QtGui.abi3.so \
        ! -name QtWidgets.abi3.so -delete
    find "${q:?}" -maxdepth 1 -type f -perm -u+x ! -name '*.so*' ! -name '*.py' -delete
    for n in Qml Quick Designer Help Sql Test Labs UiTools EglFS EglFs Lottie WaylandCompositor \
             WaylandEglCompositor Print Concurrent VirtualKeyboard; do
        find "${q:?}/Qt/lib" -name "libQt6$n*" -delete
    done
    rm -f "${q:?}"/libpyside6qml.*
    for d in "$q"/Qt/plugins/*; do
        case "$(basename "$d")" in
            wayland-*-server) rm -rf "${q:?}/Qt/plugins/$(basename "${d:?}")" ;;
            platforms|platformthemes|platforminputcontexts|styles|imageformats|iconengines|wayland-*|xcbglintegrations) ;;
            *) rm -rf "${q:?}/Qt/plugins/$(basename "${d:?}")" ;;
        esac
    done
    for n in eglfs linuxfb minimalegl vnc vkkhrdisplay; do rm -f "${q:?}/Qt/plugins/platforms/libq$n.so"; done
    for n in pdf tiff webp wbmp tga icns; do rm -f "${q:?}/Qt/plugins/imageformats/libq$n.so"; done
    find "${q:?}/Qt/plugins/platforminputcontexts" -name '*virtualkeyboard*' -delete
    # xcb-Hilfsbibliotheken beilegen, die auf Mint/Debian oft fehlen
    for n in icccm image keysyms render-util util; do
        for f in /usr/lib/x86_64-linux-gnu/libxcb-$n.so.? /usr/lib64/libxcb-$n.so.?; do
            [ -e "$f" ] || continue
            cp -L "$f" "$q/Qt/lib/"; chmod 755 "$q/Qt/lib/$(basename "$f")"
            patchelf --set-rpath '$ORIGIN' "$q/Qt/lib/$(basename "$f")"
        done
    done
    # libxcb-cursor aus conda-forge: läuft ab glibc 2.17, die von neuen Systemen erst ab 2.38
    local c="$WORK/downloads/xcb-util-cursor.conda"
    [ -f "$c" ] || curl -fsSL -o "$c" https://conda.anaconda.org/conda-forge/linux-64/xcb-util-cursor-0.1.6-hb03c661_0.conda
    echo "c2be9cae786fdb2df7c2387d2db31b285cf90ab3bfabda8fa75a596c3d20fc67  $c" | sha256sum -c --quiet
    need unzip unzip; need zstd zstd
    mkdir -p "$WORK/xcbcursor"
    unzip -qo "$c" -d "$WORK/xcbcursor"
    zstd -dqc "$WORK"/xcbcursor/pkg-*.tar.zst | tar -x -C "$WORK/xcbcursor"
    install -m 755 "$(readlink -f "$WORK/xcbcursor/lib/libxcb-cursor.so.0")" "$q/Qt/lib/libxcb-cursor.so.0"
    patchelf --set-rpath '$ORIGIN' "$q/Qt/lib/libxcb-cursor.so.0"
    # Sicherung: nichts darf ein neueres System verlangen als Ubuntu 22.04 / Mint 21 (glibc 2.35)
    local neu
    neu="$(find "$app" -type f -name '*.so*' -exec objdump -T {} + 2>/dev/null | grep -oE 'GLIBC_2\.[0-9]+' | sort -uV | tail -1)"
    [ "$(printf '%s\nGLIBC_2.35\n' "$neu" | sort -V | tail -1)" = GLIBC_2.35 ] || { echo "Zu neue glibc verlangt: $neu"; exit 1; }
    install -m 755 "$ROOT/paket/start.sh" "$app/alignator"
    install -m 755 "$ROOT/paket/angemeldete.sh" "$app/angemeldete.sh"
    cp "$ROOT/README.md" "$app/LIESMICH.md"; cp "$ROOT/AENDERUNGEN.txt" "$app/"; cp "$ROOT/LICENSE" "$ROOT/QUELLEN.md" "$app/"; cp -r "$ROOT/lizenzen" "$app/lizenzen"
    "$app/python/bin/python3" -I -m compileall -q -j 0 -s "$app" -p /opt/alignator "$lib" >/dev/null || true
    touch "$WORK/linux.fertig"
}

system_baum() { # Ziel: Dateien an ihren Plätzen im System
    local z="${1:?}"
    rm -rf "${z:?}"
    mkdir -p "$z/opt" "$z/usr/bin" "$z/usr/share/applications" \
        "$z/usr/share/icons/hicolor/256x256/apps" "$z/usr/share/icons/hicolor/scalable/apps"
    cp -a "$WORK/linux" "$z/opt/alignator"
    ln -s /opt/alignator/alignator "$z/usr/bin/alignator"
    install -m 644 "$ROOT/paket/alignator.desktop" "$z/usr/share/applications/"
    install -m 644 "$ROOT/alignator/daten/alignator.png" "$z/usr/share/icons/hicolor/256x256/apps/"
    install -m 644 "$ROOT/alignator/daten/alignator.svg" "$z/usr/share/icons/hicolor/scalable/apps/"
    # Beschreibung für den Softwaremanager: ohne sie zeigt er das Programm nicht als installiert an
    mkdir -p "$z/usr/share/metainfo"
    sed "s#<launchable type=\"desktop-id\">.*</launchable>#<launchable type=\"desktop-id\">alignator.desktop</launchable>#; \
         s#@ID@#$FLATPAK_ID#g; s#@VERSION@#$VERSION#g" "$ROOT/paket/metainfo.xml" > "$z/usr/share/metainfo/$FLATPAK_ID.metainfo.xml"
    chmod 644 "$z/usr/share/metainfo/$FLATPAK_ID.metainfo.xml"
}

bau_appimage() {
    need mksquashfs squashfs-tools
    linux_baum
    local d="$WORK/AppDir"; system_baum "$d"
    rm -f "${d:?}/usr/bin/alignator"
    install -m 755 "$ROOT/paket/AppRun" "$d/AppRun"
    sed '/^Actions=/,$d; s#^Exec=.*#Exec=AppRun#' "$ROOT/paket/alignator.desktop" > "$d/alignator.desktop"
    cp "$ROOT/alignator/daten/alignator.png" "$d/alignator.png"
    ln -s alignator.png "$d/.DirIcon"
    local rt="$WORK/downloads/runtime-x86_64"
    [ -f "$rt" ] || curl -fL -o "$rt" https://github.com/AppImage/type2-runtime/releases/download/continuous/runtime-x86_64
    mksquashfs "$d" "$WORK/app.squashfs" -root-owned -noappend -comp zstd -Xcompression-level 19 -quiet -no-progress
    cat "$rt" "$WORK/app.squashfs" > "$OUT/Alignator-$VERSION-x86_64.AppImage"
    chmod 755 "$OUT/Alignator-$VERSION-x86_64.AppImage"
}

bau_deb() {
    need dpkg-deb dpkg
    linux_baum
    local d="$WORK/deb"; system_baum "$d"; mkdir "$d/DEBIAN"
    mkdir -p "$d/usr/share/doc/alignator"; ln -s /opt/alignator/QUELLEN.md "$d/usr/share/doc/alignator/copyright"
    cat > "$d/DEBIAN/control" <<EOT
Package: alignator
Version: $VERSION
Architecture: amd64
Maintainer: Sascha Pape <alignator@localhost>
Conflicts: sternstapler
Replaces: sternstapler
Installed-Size: $(du -sk "$d/opt" | cut -f1)
Depends: libc6 (>= 2.34), libgl1, libegl1, libfontconfig1, libxkbcommon0, libxkbcommon-x11-0, libdbus-1-3, libglib2.0-0 | libglib2.0-0t64, libxcb-shape0, libxcb-xkb1, libxcb-randr0, libxcb-xfixes0, libxcb-sync1, libxcb-shm0, libxcb-render0, libxcb1, libx11-6, libx11-xcb1, libwayland-client0, libwayland-cursor0, libwayland-egl1, util-linux, procps
Recommends: ffmpeg, libvulkan1, mesa-vulkan-drivers, pkexec | policykit-1
Section: graphics
Priority: optional
Description: Astrofotos stapeln
 Richtet Sternaufnahmen aus und stapelt sie, mit KI-Himmelsmaske.
EOT
    cat > "$d/DEBIAN/postinst" <<'EOT'
#!/bin/sh
[ "$1" = configure ] || exit 0
command -v appstreamcli >/dev/null 2>&1 && appstreamcli refresh-cache --force >/dev/null 2>&1
/opt/alignator/angemeldete.sh --einrichten
exit 0
EOT
    cat > "$d/DEBIAN/prerm" <<'EOT'
#!/bin/sh
[ "$1" = remove ] || exit 0
/opt/alignator/angemeldete.sh --entfernen
rm -rf /opt/alignator  # ohne postrm bleibt auch kein Resteintrag in der Paketliste
exit 0
EOT
    chmod 755 "$d/DEBIAN/postinst" "$d/DEBIAN/prerm"
    dpkg-deb --root-owner-group -Zxz -b "$d" "$OUT/Alignator-$VERSION-Debian-Ubuntu-Mint.deb" >/dev/null
}

bau_flatpak() { # Paket zum Weitergeben; die Laufzeit kommt bei der Installation von Flathub
    need flatpak flatpak
    linux_baum
    local d="$WORK/flatpak" id=$FLATPAK_ID; rm -rf "${d:?}" "${WORK:?}/flatpak-repo"
    mkdir -p "$d/files/bin" "$d/files/share/applications" "$d/files/share/metainfo" "$d/var" \
        "$d/files/share/icons/hicolor/256x256/apps" "$d/files/share/icons/hicolor/scalable/apps"
    cp -a "$WORK/linux" "$d/files/alignator"
    rm -f "$d/files/alignator/angemeldete.sh"
    printf '#!/bin/sh\nexec /app/alignator/alignator "$@"\n' > "$d/files/bin/alignator"; chmod 755 "$d/files/bin/alignator"
    sed "/^Actions=/,\$d; s#^Exec=.*#Exec=alignator#; s#^Icon=.*#Icon=$id#; s#^StartupWMClass=.*#StartupWMClass=$id#" \
        "$ROOT/paket/alignator.desktop" > "$d/files/share/applications/$id.desktop"
    sed "s#@ID@#$id#g; s#@VERSION@#$VERSION#g" "$ROOT/paket/metainfo.xml" > "$d/files/share/metainfo/$id.metainfo.xml"
    cp "$ROOT/alignator/daten/alignator.png" "$d/files/share/icons/hicolor/256x256/apps/$id.png"
    cp "$ROOT/alignator/daten/alignator.svg" "$d/files/share/icons/hicolor/scalable/apps/$id.svg"
    mkdir -p "$d/export/share"; cp -r "$d/files/share/applications" "$d/files/share/icons" "$d/files/share/metainfo" "$d/export/share/"
    sed -i 's#^Exec=.*#Exec=/usr/bin/flatpak run --branch=stable --arch=x86_64 --command=alignator '"$id"'#' "$d/export/share/applications/$id.desktop"
    echo "X-Flatpak=$id" >> "$d/export/share/applications/$id.desktop"
    cat > "$d/metadata" <<EOT
[Application]
name=$id
runtime=org.freedesktop.Platform/x86_64/25.08
sdk=org.freedesktop.Sdk/x86_64/25.08
command=alignator

[Context]
shared=network;ipc;
sockets=x11;wayland;fallback-x11;
devices=dri;
filesystems=home;/media;/run/media;/mnt;
EOT
    flatpak build-export --disable-sandbox --arch=x86_64 "$WORK/flatpak-repo" "$d" stable
    flatpak build-bundle --arch=x86_64 --runtime-repo=https://dl.flathub.org/repo/flathub.flatpakrepo \
        "$WORK/flatpak-repo" "$OUT/Alignator-$VERSION.flatpak" "$id" stable
}

bau_rpm() {
    need rpmbuild rpm-build
    linux_baum
    system_baum "$WORK/rpmroot"
    cat > "$WORK/alignator.spec" <<EOT
Name: alignator
Version: $VERSION
Release: 1
Summary: Astrofotos stapeln
License: GPL-3.0-or-later
AutoReqProv: no
Provides: application() application(alignator.desktop) metainfo() metainfo($FLATPAK_ID.metainfo.xml)
Obsoletes: sternstapler <= 3.0
Conflicts: sternstapler
Requires: libGL.so.1()(64bit), libEGL.so.1()(64bit), libfontconfig.so.1()(64bit), libxkbcommon.so.0()(64bit), libxkbcommon-x11.so.0()(64bit), libdbus-1.so.3()(64bit), libglib-2.0.so.0()(64bit), libX11.so.6()(64bit), libX11-xcb.so.1()(64bit), libxcb.so.1()(64bit), libxcb-shape.so.0()(64bit), libxcb-xkb.so.1()(64bit), libxcb-randr.so.0()(64bit), libwayland-client.so.0()(64bit), libwayland-cursor.so.0()(64bit), libwayland-egl.so.1()(64bit), util-linux, procps-ng
Recommends: ffmpeg-free, vulkan-loader, mesa-vulkan-drivers, polkit
%global debug_package %{nil}
%global __os_install_post %{nil}
%global _build_id_links none
%description
Richtet Sternaufnahmen aus und stapelt sie, mit KI-Himmelsmaske.
%install
mkdir -p %{buildroot}
cp -a "$WORK/rpmroot/." %{buildroot}/
%post
/opt/alignator/angemeldete.sh --einrichten || :
%preun
if [ "\$1" = 0 ]; then /opt/alignator/angemeldete.sh --entfernen || : ; fi
%postun
if [ "\$1" = 0 ]; then rm -rf /opt/alignator; fi
%files
%defattr(-,root,root,-)
/opt/alignator
/usr/bin/alignator
/usr/share/applications/alignator.desktop
/usr/share/icons/hicolor/256x256/apps/alignator.png
/usr/share/icons/hicolor/scalable/apps/alignator.svg
/usr/share/metainfo/$FLATPAK_ID.metainfo.xml
EOT
    rpmbuild -bb --quiet --target x86_64 --define "_topdir $WORK/rpmbuild" \
        --define "_binary_payload w19.zstdio" "$WORK/alignator.spec"
    cp "$WORK/rpmbuild/RPMS/x86_64/alignator-$VERSION-1.x86_64.rpm" "$OUT/Alignator-$VERSION-Fedora.rpm"
}

win_python() { # Name, Plattform, Prüfsumme, Paketliste, pip-Plattform, Bits
    local app="$WORK/$1" d; rm -rf "${app:?}"; python_holen "$2" "$3" "$app"
    local lib="$app/python/Lib"
    for d in $TRIM_PY; do rm -rf "${lib:?}/${d:?}"; done
    for d in include libs tcl Scripts share; do rm -rf "${app:?}/python/${d:?}"; done
    find "${app:?}/python/DLLs" \( -name '_tkinter*' -o -name 'tcl*' -o -name 'tk*' -o -name '_test*' \) -delete
    pakete "$lib/site-packages" "$4" "$5"
    find "${lib:?}/site-packages/alignator/native" -type f ! -name "kern$6.dll" ! -name "libraw$6.dll" -delete
    cp "$ROOT/alignator/daten/alignator.ico" "$app/"
    sed 's/$/\r/' "$ROOT/README.md" > "$app/LIESMICH.txt"; sed 's/$/\r/' "$ROOT/AENDERUNGEN.txt" > "$app/AENDERUNGEN.txt"; sed 's/$/\r/' "$ROOT/LICENSE" > "$app/LICENSE.txt"
    sed 's/$/\r/' "$ROOT/QUELLEN.md" > "$app/QUELLEN.txt"; cp -r "$ROOT/lizenzen" "$app/lizenzen"
}

bau_windows() {
    need makensis nsis; need x86_64-w64-mingw32-gcc gcc-mingw-w64; need i686-w64-mingw32-g++ g++-mingw-w64
    sh "$ROOT/native/bauen.sh"; bash "$ROOT/native/libraw_bauen.sh" "$WORK/libraw" win64 win32
    win_python win64 x86_64-pc-windows-msvc $SHA_WIN requirements.txt win_amd64 64
    win_python win32 i686-pc-windows-msvc $SHA_WIN32 requirements-win32.txt win32 32
    local q="$WORK/win64/python/Lib/site-packages/PySide6" d
    find "${q:?}" -maxdepth 1 -name '*.exe' -delete
    find "${q:?}" -maxdepth 1 -name 'Qt*.pyd' ! -name QtCore.pyd ! -name QtGui.pyd ! -name QtWidgets.pyd -delete
    find "${q:?}" -maxdepth 1 -name 'Qt6*.dll' ! -name Qt6Core.dll ! -name Qt6Gui.dll ! -name Qt6Widgets.dll \
        ! -name Qt6Svg.dll ! -name Qt6Network.dll -delete
    rm -f "${q:?}/opengl32sw.dll" "${q:?}/plugins/imageformats/qpdf.dll" "${q:?}"/pyside6qml.* "${q:?}"/*.lib
    for d in "$q"/plugins/*; do
        case "$(basename "$d")" in
            platforms|styles|imageformats|iconengines) ;;
            *) rm -rf "${q:?}/plugins/$(basename "${d:?}")" ;;
        esac
    done
    q="$WORK/win32/python/Lib/site-packages/PyQt5"
    find "${q:?}" -maxdepth 1 -name 'Qt*.pyd' ! -name QtCore.pyd ! -name QtGui.pyd ! -name QtWidgets.pyd -delete
    find "${q:?}" -maxdepth 1 -name '*.pyi' -delete
    for d in bindings uic Qt5/qml Qt5/translations Qt5/qsci; do rm -rf "${q:?}/${d:?}"; done
    find "${q:?}/Qt5/bin" -type f ! -iname 'Qt5Core.dll' ! -iname 'Qt5Gui.dll' ! -iname 'Qt5Widgets.dll' \
        ! -iname 'Qt5Svg.dll' ! -iname 'msvcp*' ! -iname 'vcruntime*' ! -iname 'concrt*' -delete
    for d in "$q"/Qt5/plugins/*; do
        case "$(basename "$d")" in
            platforms|styles|imageformats|iconengines) ;;
            *) rm -rf "${q:?}/Qt5/plugins/$(basename "${d:?}")" ;;
        esac
    done
    makensis -V2 -INPUTCHARSET UTF8 -DVERSION="$VERSION" -DVERSION4="$(echo "$VERSION.0.0.0" | cut -d. -f1-4)" -DSRC64="$WORK/win64" -DSRC32="$WORK/win32" \
        -DOUT="$OUT/Alignator-$VERSION-Setup.exe" "$ROOT/paket/setup.nsi"
}

rm -f "${WORK:?}/linux.fertig"
for ziel in "$@"; do
    case "$ziel" in
        appimage|deb|rpm|flatpak|windows) echo "== $ziel"; "bau_$ziel" ;;
        *) echo "Unbekanntes Ziel: $ziel"; exit 1 ;;
    esac
done
ls -lh "$OUT"
