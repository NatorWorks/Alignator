#!/bin/sh
# Legt Verknüpfungen für gerade angemeldete Benutzer an (--einrichten) oder entfernt sie
# (--entfernen). Läuft bei der Installation als root und wechselt je Benutzer die Rechte.
# Wer nicht angemeldet ist, bekommt sie beim ersten Programmstart.
# neues Symbol bekannt machen, bevor die Verknüpfungen entstehen
[ "$1" = --einrichten ] && gtk-update-icon-cache -q -f /usr/share/icons/hicolor >/dev/null 2>&1
for dir in /run/user/[1-9]*; do
    [ -S "$dir/bus" ] || continue
    uid="${dir##*/}"
    [ "$uid" -ge 1000 ] || continue
    user="$(id -nu "$uid" 2>/dev/null)" || continue
    home="$(getent passwd "$uid" | cut -d: -f6)"
    [ -d "$home" ] || continue
    desk=""
    for p in $(pgrep -u "$uid" -x 'gnome-shell|cinnamon|plasmashell' 2>/dev/null); do
        case "$(cat "/proc/$p/comm" 2>/dev/null)" in
            cinnamon*) desk="X-Cinnamon" ;; plasmashell*) desk="KDE" ;; gnome-shell*) desk="GNOME" ;;
        esac
    done
    runuser -u "$user" -- env HOME="$home" XDG_RUNTIME_DIR="$dir" XDG_CURRENT_DESKTOP="$desk" \
        DBUS_SESSION_BUS_ADDRESS="unix:path=$dir/bus" \
        timeout 60 /opt/alignator/alignator "$1" >/dev/null 2>&1 || true
done
exit 0
