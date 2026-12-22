# Host files

For the machine that owns the GPU. With Proxmox that is the host, because `power1_cap` is read-only in an unprivileged container.

```bash
install -m 755 r9700-powercap /usr/local/sbin/
install -m 644 r9700-powercap.service r9700-powercap.timer /etc/systemd/system/
install -m 644 90-r9700-powercap.rules /etc/udev/rules.d/
systemctl daemon-reload && systemctl enable --now r9700-powercap.timer
udevadm control --reload
cat /sys/class/drm/card*/device/hwmon/hwmon*/power1_cap      # 210000000 = 210 W
```

- The limit is set in **two places**, in microwatts: `CAP` in the script and `power1_cap` in the udev rule. Allowed are 210–300 W.
- `WEDGED` is the event amdgpu sends after a GPU reset. Boot rule and timer are in daily use here. I have not confirmed the reset rule with a real reset.
- `lxc-gpu.conf.example` shows the lines for `/etc/pve/lxc/<CTID>.conf`.
