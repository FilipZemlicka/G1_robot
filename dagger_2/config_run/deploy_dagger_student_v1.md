# Desktopové nasazení studenta v1

Spuštění z kořene RoboVerse v prostředí s PyTorch, OpenCV, NumPy, PyYAML,
Tkinter a Pillow:

```bash
python config_run/deploy_dagger_student_v1.py
```

Program má již nastaveno:

- Model `/home/student/G1/dagger/model/student_model_step_98125.pth`.
- Layout `config_run/output/dagger_separate/deployment_layout.json`.
- PC server `http://192.168.124.101:8080`.
- Knihovnu `/home/student/G1/server_v8/pc_server/external_control_client.py`.

Všechny cesty lze změnit pomocí `--model`, `--layout`, `--server-url` a
`--client-dir`. Server, kamera D455 a přenos motorové telemetrie musí běžet.
GUI vyžaduje dostupný desktopový displej. Nenahrává se nic na robot ani se
automaticky nerestartují služby serveru.

## Ovládání GUI

Výchozí režim je **náhled**: běží kamera, čtení kloubů a inference, ale
nevzniká řídicí session a neposílají se pohybové příkazy.

- **Povolit pohyb: paže + pas** aktivuje WalkingArms a následně předává 14
  kloubových cílů paží a tři cíle pasu. Předem se kontroluje FSM 501, nové API
  PC serveru a podpora pasu v receiveru. Robot musí být připraven v Regular.
- **Povolit chůzi** lze zapnout samostatně, když je pohyb povolen. Výstup
  `[vx,vy,yaw_rate]` se převede podle aktivních limitů serveru do `[-1,1]`.
- Vypnutí chůze odešle při dalším kroku nulovou rychlost a ponechá řízení
  paží/pasu. Tlačítko **VYPNOUT POHYB** nebo **Esc** vypne oba přepínače a
  ukončí session (nulová rychlost, stop/walk_disable/arm_raw_disable).
- Změnu rychlostních limitů potvrďte tlačítkem **Použít rychlosti**. Hodnota
  `0` vypíná příslušný klientský limit; interní limity receiveru zůstávají.
- Zavření okna ukončí session a síťovou smyčku.

Robotický kontrolér může po vypnutí policy stále vykonávat vlastní regulaci
postoje a rovnováhy. Vypnutí se zpracovává v řídicí smyčce, již odeslaný příkaz
může dobíhat. Toto GUI není nouzové zastavení robota. Pokud se inference nebo
přenos zasekne, nezávislý watchdog WalkingArms se pokusí session uvolnit.
Při chybě se pohyb vypne a **sám se znovu nezapne**.

Síť a inference jsou na pracovním vlákně; GUI zůstává dostupné i při čekání
na robotická data. Akce připravená před vypnutím pohybu během inference se
po vypnutí neodešle. Při přepnutí nastavení těsně před odesláním se krok
vynechá a nové nastavení se použije v následujícím kroku.

## Co ukazuje okno

Vlevo je zdrojový obraz D455 a zvětšený přesný vstup sítě. Vpravo všech
34 akcí, včetně softwarových prstů:

| Sloupec | Význam |
|---|---|
| Policy | Výstup neuronové sítě před ořezem |
| Příští cíl | Akce po ořezu, rychlostním omezení a vypnutí chůze |
| Posl. potvrzeno | Poslední přijatý cíl podle odpovědi serveru `safe_targets` |
| Použití | Náhled, odesílání, vypínání, chůze ON/OFF nebo virtuální prst |

Potvrzený cíl není měřená poloha motoru. Všechny kloubové hodnoty v tabulce
jsou v souřadnicích tréninku [rad]; při kalibraci se skutečné drátové příkazy
převádějí mapováním. Směr chůze je zobrazen v m/s, m/s a rad/s. Prsty se nikdy
neodesílají na hardware a sloupec potvrzení je pro ně prázdný.

Při neaktivním pohybu se příští cíle počítají od aktuálně naměřených poloh.
Při aktivním řízení navazují na poslední cíle přijaté serverem, včetně úprav
kolizního filtru. Při aktivaci se nejprve zachytí aktuální postoj a cíle začnou
v následujícím kroku; neprovádí se okamžitý skok na návrh sítě.

## Historický observation space

Checkpoint má 31 kloubových vstupů a 34 akcí. Zachovává se přesně pořadí
`obs[:,3:34]` z exportu; software tento natrénovaný vstup nepřepisuje na jiný.
Zahrnuje 9 kloubů nohou, 3 pasu, 7 levé paže, 7 levých prstů a 5 pravé paže.
Pravé prsty a pravé zápěstí pitch/yaw nejsou vstupem, přesto pro ně síť vydává
akce. Jejich doplnění do vstupu by vyžadovalo odpovídající přetrénování.

Všechny skutečné klouby pro vstupy i odesílané cíle se čtou ze SSE `/events`.
Prsty mají virtuální stav; do vstupu se vloží pouze ty položky, které jsou v
exportu. Výchozí virtuální rychlost je 2 rad/s; `--finger-speed 0` používá
předchozí cíle přímo. RGB se převádí na 128×128, RGB/255; klouby jsou přímo v
radiánech, bez další normalizace.

## Nastavení a kontrola

```bash
# Ověření skutečného checkpointu, bez GUI, sítě a robota:
python config_run/deploy_dagger_student_v1.py --check-model

# Výslovné spuštění v náhledu:
python config_run/deploy_dagger_student_v1.py --no-motion --no-walking

# Aktivace po ověření konfigurace; na robotovi musí běžet nový receiver:
python config_run/deploy_dagger_student_v1.py --motion --walking
```

Klientské limity mají výchozí hodnoty `--max-joint-speed 0.5` a
`--max-waist-speed 0.2` [rad/s]. `--joint-map` používá stejné YAML mapování
`real_name/sign/offset` jako původní spouštěč. `--hz` mění cílovou frekvenci,
jinak se použije 100 Hz z tréninkového exportu. Skutečné časování závisí na
inference, kameře a serveru; spodní panel zobrazuje délku cyklu a stáří kloubů.
Čas NX a počítače musí být synchronizovaný kvůli kontrole stáří telemetrie.
JPEG endpoint neposkytuje ověřitelný čas expozice kamery.

`--duration N` po N sekundách ukončí pracovní smyčku, uvolní session a ponechá
okno s výsledkem. Pro nový běh je potřeba program spustit znovu.

Základní testy bez robota:

```bash
python -m unittest metasim.test.test_deploy_dagger_student_v1
```

Ověřeno: načtení skutečného checkpointu 98125 a inference, konstrukce Tk GUI
s oběma obrazy a 34 řádky akcí, přepínání pohybu/chůze na falešném adaptéru,
vypnutí během inference, virtuální vstupy a zobrazení potvrzených cílů.
Skutečná řídicí session ani pohyb na robotovi při vývoji spuštěny nebyly.
