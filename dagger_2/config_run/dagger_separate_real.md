# DAgger separate na reálném G1 přes server_v8

Spouštěcí program: `config_run/deploy_dagger_separate_real.py`. Používá checkpoint
jednoho vision studenta z `python config_run/main_separate.py chairman_separate/train_dagger`.
Šest PPO učitelů pro nasazení nepotřebuje. Na robot nebyl při vývoji poslán žádný
příkaz; testy běží s nahrazeným přenosem a skutečnou knihovnou WalkingArms.

## Spuštění

Z kořene RoboVerse, v prostředí s PyTorch, OpenCV, NumPy a PyYAML, nejprve spusťte
inference na reálných vstupech bez aktivace řízení:

```bash
python config_run/deploy_dagger_separate_real.py \
  --model /cesta/dagger_separate/student_model_final.pth \
  --layout config_run/output/dagger_separate/deployment_layout.json \
  --server-url http://192.168.124.101:8080 \
  --enable-waist --show-input --duration 10
```

Program čte D455 a `/events`, ale nevytváří externí řídicí session a neimportuje
WalkingArms. POST `/api/streams` pouze zapíná kameru; již běžící kameru lze použít
s `--no-enable-camera-stream`. Ztráta dat nebo chybějící fyzické klouby způsobí
ukončení. `Q` v okně obrazu nebo `Ctrl+C` ukončí smyčku.

Pro skutečné řízení paží připravte robota stávajícím rozhraním do **Regular
FSM 501** a přidejte:

```bash
--enable-robot --client-dir /home/student/G1/server_v8/pc_server
```

`--enable-robot` zavolá `WalkingArms.start()`: server tím převezme externí řízení,
povolí raw paže a aktivuje walking mode. Bez `--enable-walking` program stále
posílá nulovou rychlost. Robotovi zůstává vlastní řízení postoje a rovnováhy.

Pro použití směrového výstupu policy přidejte **také** `--enable-walking`.
Maxima rychlostí se načtou z `GET /api/robot-command -> state.limits`; převod je
`[vx,vy,yaw_rate] / [limits.vx,limits.vy,limits.yaw]`, s ořezem do `[-1,1]`.
Volitelné `--velocity-max VX VY YAW` pouze ověřuje shodu se serverem. Rychlostní
profil se před během nastavuje běžným rozhraním; server během externí session
blokuje běžné ruční změny mimo nouzové akce.

## Pas s novým receiverem v server_v8/code

Nový `code/g1_robot_command_receiver.py` podporuje `waist_yaw`, `waist_roll`
a `waist_pitch` přes tentýž NX příkaz `arm_raw_set_targets` jako paže.
`code/g1_nx.toml` spouští právě tento monolitický receiver. Soubory v `old stuff`
nejsou jeho závislosti. Receiver publikuje měřený `waist_actual_q`, explicitní
`waist_target_q` a průběžný výstup `waist_hold_q`.

Policy pas zapíná **`--enable-waist`**. Bez něj zůstává původní chování receiveru
pro pas; student jeho cíle neposílá. Chůze se nadále povoluje samostatným
`--enable-walking`. Pro paže a pas bez směrových příkazů policy tedy použijte:

```bash
python config_run/deploy_dagger_separate_real.py \
  --model /cesta/dagger_separate/student_model_final.pth \
  --layout config_run/output/dagger_separate/deployment_layout.json \
  --enable-robot --enable-waist --max-waist-speed 0.2 --show-input
```

Aktualizovaný klient nabízí:

```python
robot.step(
    arms={"left_elbow": 1.2},
    waist={"waist_yaw": 0.1, "waist_roll": 0.0, "waist_pitch": 0.0},
    velocity={"x": 0.0, "y": 0.0, "yaw": 0.0},
)
robot.set_waist({"waist_yaw": 0.1})
measured = robot.get_waist_positions()
```

Pro použití klienta je stále potřeba aktivní session `robot.start()`; tento
fragment se při čtení návodu nevykonává. Všechny kloubové hodnoty jsou v radiánech.
`get_waist_positions()` vrací měření, nikoliv zachycenou polohu/cíl.

Změny jsou v pěti souborech PC serveru: `external_control_client.py`,
`g1_server/constants.py`, `g1_server/external_control.py`,
`g1_server/http_handler.py`, `g1_server/ik_solver.py`. **Po aktualizaci restartujte
PC server** a ověřte, že na G1 běží nový receiver. Není potřeba přepisovat jeho
DDS řízení; pas už podporuje. Pro přenos změn na další PC je v RoboVerse také
`config_run/server_v8_waist.patch` (aplikuje se z kořene `server_v8/pc_server`).

Klient používá samostatný HTTP klíč `waist`; PC server validuje celý požadavek,
zkontroluje paže a pas společně kolizním filtrem a odešle jeden společný NX
slovník `targets`. Výstup `safe_targets` zachovává jen požadované osy pasu,
takže částečný příkaz nepřebírá další osy. Dosavadní payload `arms` může rovněž
obsahovat explicitní názvy pasu (`--waist-route arms`), doporučená cesta je však
`--enable-waist` a `step(waist=...)`.

Před aktivací studenta se ověří podpora pasu na PC i měření nového NX receiveru.
Také samostatný klient před prvním příkazem `waist` v session kontroluje podporu,
aby starý HTTP server nemohl klíč tiše zahodit. Meze pasu jsou yaw ±2.618 rad,
roll/pitch ±0.52 rad; NaN/Inf a duplicitní či neznámé klouby se odmítají.

Existující kolizní filtr nyní zahrnuje požadovanou polohu pasu do konfigurace
robota. Rozsah geometrických kontrol zůstává stejný (páry paže–tělo a paže–paže);
nejde o novou kontrolu rovnováhy nebo všech kontaktů dolní části těla. Souběh
nové politiky s reálným locomotion kontrolérem se musí ověřit na hardwaru;
offline testy toto chování neprokazují.

## Vstupy, pořadí a normalizace

| Vlastnost | Hodnota |
|---|---|
| RGB | celkový resize na 128 × 128, BGR → RGB, NCHW float32 / 255 |
| Klouby | naměřené radiány, float32, bez standardizace a VecNormalize |
| Kloubový vstup | přesně `observation[:, 3:34]` podle exportu simulátoru |
| Akce | 31 absolutních poloh horní části těla + fyzikální `[vx,vy,yaw_rate]` |
| Tréninková perioda | `0.002 s × 5 = 0.01 s`, tj. 100 Hz |
| Tréninková kamera | head_link, pos `[0.08,0,0.35]`, WXYZ `[0.5,0.5,-0.5,-0.5]`, FOV 65° |

Export `config_run/output/dagger_separate/deployment_layout.json` byl zkontrolován.
Jeho 31 vstupů obsahuje 9 kloubů nohou, 3 pasu, 7 levé paže, 7 levých prstů a
5 pravé paže. Pravé zápěstí pitch/yaw ani pravé prsty nejsou ve vstupu, i když
pro ně student generuje akce. Program pořadí zachovává; pro jiné uspořádání
vstupů je potřeba odpovídající přetrénování.

Celých 29 skutečných kloubů se čte z existujícího SSE `/events`:
`g1_telemetry_v3.motors[i].q`, podle motorových indexů 0–28. Virtuální prsty se
vkládají do odpovídajících položek. Nikdy nenahrazujeme nohy/pas nulami nebo
výstupem modelu. Čas měření je `time_unix - source_age_s.lowstate`.

Před během musí fungovat NX telemetry sender, např.
`nx/g1_telemetry_udp_sender_v3.py`, PC server a D455 sender. Čas NX a stroje
s policy musí být synchronizovaný, jinak kontrola stáří měření běh odmítne.
Parametry DDS rozhraní a UDP cíle použijte ze své běžící konfigurace serveru.

D455 se čte přes `/camera/d455.jpg`. Typ kamery sám nezaručuje shodné FOV,
umístění či poměr stran s tréninkem. Automatický středový ořez, ImageNet
normalizaci ani další násobení akcí nepřidáváme. HTTP JPEG neobsahuje ověřitelný
čas expozice; cache-busting dotaz neprokazuje čerstvost obrazu.

## Virtuální prsty a rychlosti

- `--max-joint-speed 0.5`: omezení změny cíle paží v rad/s; `0` vypíná limit klienta.
- `--max-waist-speed 0.2`: limit cíle pasu v rad/s; `0` vypíná pouze klientský limit pasu.
- `--finger-speed 2`: virtuální prsty sledují cíl nejvýše 2 rad/s.
- `--finger-speed 0`: při dalším kroku se použije předchozí cíl prstů přímo.
- `--hz HZ`: změní frekvenci; výchozí je 100 Hz z exportu.
- `--max-data-age 0.5`: maximální stáří kloubového měření a interval aktualizace policy.
- `--command-timeout 0.5`: timeout běžného HTTP příkazu/heartbeatu.

Virtuálně se vede stav všech 14 prstových kloubů, inicializovaných podle
simulační konfigurace; do sítě vstupují jen položky definované exportem.
Jejich výstupy nikdy nejdou na hardware. Virtuální stav nevytváří skutečný
úchop ani náhradu hmotnosti chybějících rukou.

Na NX existuje **další nezávislé omezení** `--arm-joint-speed` (výchozí 0.5 rad/s).
Pas má navíc NX `--waist-joint-speed` (výchozí 0.20 rad/s).
Vypnutí klientských limitů tyto NX limity nevypne. Výchozí receiver také
publikuje paže na 50 Hz a walking příkazy na 10 Hz, zatímco telemetry sender má
výchozích 30 Hz. Tyto frekvence jsou jiné než 100 Hz studenta. Smyčka může
zpracovávat opakované vzorky a běžet pomaleji podle HTTP, collision filtru a
inference. Log vypisuje skutečný `cycle` a překročení periody `overrun`;
100 Hz je cíl, nikoliv záruka. Změny frekvencí NX je nutné ověřit na konkrétním
firmwaru, nikoli jen zvýšit číslo na straně policy.

Před aktivací se kontrolují vstupy a provede první inference. První cíle navazují
na naměřenou polohu. Ořez action space a serverový self-collision filtr zůstávají
aktivní; další limiter navazuje na `safe_targets` přijaté serverem.

Nezávislý lokální watchdog se při zastavení úspěšných kroků pokusí uvolnit externí
session. Běžné chyby ukončí smyčku, pošlou nulovou rychlost a zavřou WalkingArms;
server pak volá stop, walk_disable a arm_raw_disable. Zablokování nebo odpojení
sítě může zpozdit zastavení; dál platí watchdog serveru a velocity watchdog NX.
Program nenahrazuje nouzové zastavení robota.

## Kalibrace a soubory

`--joint-map mapping.yaml` podporuje přejmenování, znaménko a offset:

```yaml
left_elbow_joint:
  real_name: left_elbow
  sign: 1
  offset: 0.0
```

Platí `q_model = sign*q_real + offset`; cíle se převádějí opačně. Výchozí
mapování odstraňuje `_joint`. Ověřte nulové polohy a skutečné provozní meze
robotu; exportované limity pocházejí ze simulace.

Checkpoint není v `dagger_separate` v tomto workspace přítomen: k reálnému
spuštění je potřeba jeho konkrétní `.pth` soubor a export ze stejného tréninku.
Cestu exportu lze vynechat, pokud leží jako `deployment_layout.json` vedle modelu.
Checkpoint se načítá striktně; podporuje plain state_dict i training sidecar.

Nové tréninky ukládají export automaticky. Starší lze exportovat ve stejném
simulačním prostředí a se stejným URDF jako při tréninku:

```bash
python config_run/deploy_dagger_separate_real.py \
  --export-layout config_run/output/dagger_separate/deployment_layout.json
```

Export je již hotový; pro tento běh ho není třeba opakovat. Ostatní tréninkový
YAML lze předat přes `--training-config`. Reálné nasazení neimportuje Genesis,
PPO ani ikpy. Pro offline telemetrii lze použít `--telemetry-json positions.json`
se slovníkem poloh v radiánech (jen pro dry run).

## Testy bez robota

```bash
python -m unittest metasim.test.test_dagger_separate_real metasim.test.test_server_v8_policy metasim.test.test_server_v8_waist
```

Testy ověřují shodu s tréninkovým preprocessingem, motorové indexy, SSE,
virtuální prsty, řízení všech tří os pasu, odmítnutí starého rozhraní, oddělení preview a řízení, zastavení při starých
datech, jednotky rychlosti a watchdog skutečné WalkingArms knihovny s falešným
přenosem. Test WalkingArms se přeskočí, pokud server_v8 není na daném stroji.
