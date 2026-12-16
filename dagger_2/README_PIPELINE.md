# Samostatné řízení G1 rekurentním DAgger studentem

## Spuštění

```bash
cd /home/student/G1/dagger_2
conda activate g1
python main.py
```

Výchozí checkpoint je již v této složce:
`dagger_separate_l40s_inline_640x360_404/recurrent/student_model_step_49999.pth`.
Výchozí server: `http://192.168.124.101:8080`. Jiné cesty/adresu lze zadat pomocí
`--checkpoint`, `--config`, `--server-url`. Funguje i spuštění absolutní cestou
z jiného pracovního adresáře. Zdrojový RoboVerse se neimportuje ani nemění.

1. Po spuštění se načte model, začne čtení D455/telemetrie a běží náhled inference.
   Řídicí session nevzniká a pohybové příkazy se neposílají.
2. Vyber **Řídit paže + pas**. Volitelně vyber **Řídit také chůzi**.
   Režim samotné chůze není dostupný.
3. Nastav tři děliče rychlosti a limity kloubů, potvrď **Použít**.
4. Robot musí být již připravený v **Regular FSM 501**. Aplikace jej sama nepřepíná
   ze zero torque, damping ani jiného režimu.
5. **SPUSTIT ŘÍZENÍ POLICY** zahodí paměť náhledu, aktivuje WalkingArms a začne
   posílat paže + pas, případně i rychlosti chůze.
6. **ZASTAVIT ŘÍZENÍ / Esc** uvolní session přes stop/walk_disable/arm_raw_disable
   a resetuje GRU a předchozí akci. Náhled následně pokračuje s vlastní novou
   pamětí. Další start paměť opět vynuluje. Zavření okna zastaví i pracovní vlákna.

Přepínače režimu se během řízení zamknou: zastavit → změnit výběr → spustit.
Výběr režimu samotný nepohybuje robotem. Děliče a rychlostní limity lze měnit
i za běhu; příkaz z inference se při souběžné změně parametrů vynechá.
Pro předání paží běžnému řízení robota nejprve zastav policy a případně zruš
výběr paží. Neexistuje session pro chůzi bez paží.

## Rozdělení kódu

- `main.py`: argumenty, sestavení komponent, kontrolní režimy, start GUI.
- `interface/sensors.py`: SSE telemetrie v3 a D455 JPEG ve dvou nezávislých
  vláknech, validace dat, časů, quaternionů a všech 29 motorů.
- `interface/observation.py`: pořadí 43 q/dq, kalibrace a příprava šesti IMU hodnot.
- `interface/robot.py`: lokální klient WalkingArms, preflight FSM/pasu/session,
  omezené HTTP timeouty a nezávislý watchdog při výpadku aktualizací policy.
- `interface/controls.py`, `runtime.py`: požadavky GUI, lifecycle policy,
  ořez/rychlostní limity a potvrzené aplikované akce. Změna start/stop generace
  zruší starou inferenci, i pokud mezitím proběhne rychlé stop/start.
- `interface/recording.py`: bezztrátové FFV1 AVI a CSV, zápis na pozadí.
- `policy/student.py`: striktní načtení checkpointu, preprocessing, inference,
  GRU hidden a předchozí aplikovaná akce. Používá původní přiloženou architekturu
  `config_run/dagger_recurrent/student_net.py` a `config_run/student_vision.py`.
- `hand/dummy.py`: 14 virtuálních prstových kloubů s polohami, rychlostmi,
  mezemi a nastavitelným omezením rychlosti.
- `vizualization/gui.py`: kamera, přesný vstup policy, ovládání a skutečné časování.
  Zelený pruh ukazuje změřenou polohu kloubu od nuly, u virtuálních prstů
  jejich vypočtenou polohu. Červená ryska ukazuje cíl policy před omezením
  povelu, graficky ohraničený rozsahem stupnice.
- `robot_config.json`: fyzikální kontrakt, kalibrace, meze a výchozí polohy.

Původní překopírované deploy skripty v `config_run/` zůstávají referencí pro
starého studenta. Novou pipeline spouštěj přes **main.py**.

## Vstupy, normalizace a akce

Checkpoint určuje přesné pořadí `joint_names` a `action_names`.
Vstup: RGB **640×360**, všech **43 poloh q**, **43 rychlostí dq**, IMU
`[gyro_xyz, projected_unit_gravity_xyz]` a předchozí 34prvková aplikovaná akce.
Historický 31prvkový observation slice se nepoužívá.

D455 BGR se převede na RGB, použije stejný center crop a area resize jako při
tréninku a předá jako float RGB/255. ImageNet normalizace a proprio normalizace
se aplikují pouze uvnitř modelu z bufferů uložených v checkpointu; nic se znovu
neodhaduje z reálného streamu. Model se načítá v eval režimu, bez downloadu vah.
Deployment používá FP32 i u checkpointů s `visual_bfloat16: true`.
`--check-model` uvádí použitou přesnost v poli `visual_precision`.

Telemetrie poskytuje q [rad], dq [rad/s], gyro a quaternion WXYZ. Jednotková
světová gravitace [0,0,-1] se přetočí do rámce senzoru a potom do policy rámce.
Gyro se již považuje za vyjádřené v rámci senzoru; světová orientace se na něj
znovu neaplikuje. Accelerometer se jako gravitace nepoužívá.

Výchozí `imu_sensor_to_policy_wxyz=[1,0,0,0]` odpovídá totožné orientaci fyzického
pelvis IMU a tréninkového `imu_in_pelvis`. URDF má nulovou relativní rotaci IMU.
Živá data mají přibližně jednotkovou gravitaci a odpovídají klidovému postoji;
to samo nepotvrzuje všechny fyzické osy. Při jiné montáži uprav quaternion v configu
a ověř známým náklonem/otočením robota, že znaménka odpovídají simulaci.

`joint_map` používá položky pod modelovým názvem kloubu:

```json
{"left_elbow_joint": {"real_name": "left_elbow", "sign": 1, "offset": 0}}
```

Konvence je `q_model = sign*q_real + offset`, `dq_model = sign*dq_real`,
`q_real_target = (q_model_target-offset)/sign`. Výchozí mapování je totožné.
Konfigurace pokrývá meze a výchozí polohy z kopie `G1WithHandsCfg`; limity chůze
z tréninku jsou [0.8, 0.5, 1.57]. Původ hodnot je uveden v JSON.

Výstup má 31 absolutních kloubových cílů a [vx,vy,yaw_rate]. Na skutečný hardware
se předá 14 kloubů paží a 3 pasu; prsty se zpracují pouze virtuálně. Nohy policy
pozoruje, ale jejich motorové cíle neodesílá: chůzi vykonává řízení robota.
Předchozí akce se po úspěšném příkazu sestaví ze serverových `safe_targets`,
virtuálních prstových cílů a fyzikální rychlosti potvrzené receiverem.
Potvrzený kloubový cíl není skutečná změřená poloha motoru.

Při náhledu se skutečné klouby do předchozí akce berou z měření, chůze je nula
a virtuální prsty následují výstupy sítě. Při startu řízení se tento rollout zahodí.

## Děliče, limity a vypnutí

Tři děliče v GUI jsou nezávislé a musí být konečné a alespoň 1:
`vx/divide_x`, `vy/divide_y`, `yaw_rate/divide_yaw`. Například [2,4,2] znamená
poloviční dopřednou, čtvrtinovou boční a poloviční otáčivou rychlost.
Po tréninkovém ořezu a dělení se rychlost omezí aktuálními limity serveru a
teprve potom normalizuje do [-1,1] pro WalkingArms. V režimu pouze paží se
posílá nulová rychlost v každém kroku.

Výchozí limity: paže 0.5 rad/s, pas 0.2 rad/s, virtuální prsty 2 rad/s.
Hodnota 0 vypíná příslušný klientský limit. Interní limity NX zůstávají aktivní.
Kolizní filtr externí session je ve výchozím stavu **vypnutý**; jeho stav je
uveden v hlavičce GUI. Pro zapnutí spusť `python main.py --self-collision`.
`python main.py --no-self-collision` jej výslovně vypne. Nastavení se předává
serveru při aktivaci nové session; restart main.py sám nezapíná pohyb.
Změna cíle navazuje na poslední potvrzené `safe_targets`;
při startu na naměřený postoj. Dělení rychlostí a vypnutí chůze mění rozdělení
vstupů oproti tréninku; vyžadují ověření chování s robotem.

Chyba/stará data vypnou řízení a sama jej znovu nezapnou. Watchdog nezávisle
ukončuje session při výpadku kroků. Neúspěšné uvolnění session je viditelné
a pracovní smyčka jej zkusí znovu. Poslední chyba zůstává v GUI i po návratu
náhledu. Již odeslaný příkaz může při stopu doběhnout; nejde o nouzové zastavení.

## Nahrávání a časování

Volba **Nahrávat pruhy** je nezávislá na záznamu kamery. Ukládá polohy kloubů
a cíle policy z každé dostupné inference s jejich skutečnými časovými rozestupy.
Po vypnutí nahrávání se do složky `--record-dir` uloží `action_bars_*.html`.
Tlačítkem **Přehrát záznam…** jej otevřeš v prohlížeči. Soubor lze otevřít
i samostatně bez internetu, modelu a robota. Přehrávač má pauzu, posun v čase
a nastavitelnou rychlost.

Vedle HTML se stejným názvem relace vzniká `action_bars_*.trajectory.jsonl`.
První řádek popisuje pořadí kloubů a akcí, jednotky a limity. Každý další řádek
obsahuje index kroku, čas shodný s přehrávačem, změřené polohy (`joint_positions`),
surovou akci (`policy_output`) a cíl po klientských omezeních (`client_target`).
`command_attempt` obsahuje názvy skutečných motorů, úhly a případnou
normalizovanou rychlost předanou do transportu, včetně času pokusu v Unix sekundách.
`command_confirmation` uvádí potvrzené kloubové cíle a fyzikální rychlost
potvrzenou serverem. Mezi aktualizacemi chůze jsou obě pole rychlosti v pokusu
`null`. Pokud povel neprošel potvrzením, zůstane uložený pokus s chybou a
`command_confirmation` je `null`. V náhledu je `command_attempt` také `null`.

Přepínač **Nahrávat vstup policy** funguje i v náhledu. Volitelně:

```bash
python main.py --record-input --record-dir /tmp/dagger_videos
```

Vznikne unikátní FFV1 `.avi` v rozlišení 640×360 a CSV s indexem od nuly,
Unix časem předání snímku zapisovači a časem od začátku záznamu.
Bez popisků, se zachovanými vstupními pixely; nejde o screenshot zvětšeného GUI.
Zápis má samostatné vlákno a frontu maximálně 32 snímků. Při přeplnění se hlásí
chyba a řízení se vypne, místo aby se tiše ztrácely vstupní snímky.
Vypnutí nahrávání nebo zavření okna frontu dopíše a soubor dokončí.

AVI má FPS podle checkpointu (100 Hz); CSV zachovává skutečné časové intervaly.
Pokud inference zpomalí, přehrávání AVI může být rychlejší než reálný čas.
Kamera a telemetrie jsou snímány v oddělených vláknech a policy používá poslední
čerstvý vzorek; při pomalejší kameře se stejné snímky mohou použít vícekrát.
JPEG endpoint neobsahuje čas expozice; hlídá se stáří příjmu přes HTTP, nikoli
ověřené stáří obrazu uvnitř serveru. NX a PC musí mít synchronizované hodiny.

Policy má periodu 0.01 s. GUI ukazuje skutečný interval a délku cyklu a upozorňuje,
když inference nestíhá. Při zpoždění se nedohánějí vynechané kroky dávkou příkazů.
`vx/vy/yaw_rate` při zapnuté chůzi posílá klient hned při prvním kroku a potom
nejdříve po dalších 100 ms podle monotónních hodin. To odpovídá nastaveným 10 Hz
na NX. Mezi aktualizacemi dál posílá cíle paží a pasu a jako předchozí rychlost
předává modelu poslední hodnotu potvrzenou NX. Potvrzení popisuje přijatý požadavek.
NX volá `SetVelocity` ve vlastní smyčce.
`--max-age` (výchozí 0.5 s) je mez pro stáří dat/watchdog, nikoli garantovaná
perioda. Aktivní řízení přidá HTTP/UDP roundtripy: jeho frekvenci je třeba změřit
při následné zkoušce, samotný výkon náhledu ji negarantuje.

## Kontroly bez pohybu

### HTTP chyby a diagnostika

Odmítnutý HTTP požadavek obsahuje v GUI i terminálu metodu, endpoint, status
a konkrétní text vrácený serverem. Samotné `HTTP 400 Bad Request` neříká,
zda šlo o kolizní filtr, neplatný cíl, režim robota nebo neplatnou session.
Odmítnuté příkazy se automaticky neopakují a ochrany se nevypínají.

Chyby se ukládají do `logs/errors.jsonl`, včetně posledních požadovaných cílů
paží/pasu a rychlostí. Session tokeny se neukládají. Soubor vznikne až při
první chybě; cestu lze nastavit pomocí `--error-log`. Poslední záznam:

```bash
tail -n 1 /home/student/G1/dagger_2/logs/errors.jsonl
```

Po změně kódu restartuj main.py, aby se nové zobrazení chyb načetlo.

### Příkazy pro kontrolu

```bash
python main.py --check-model
python main.py --check-sensors
python main.py --headless --duration 6 --report /tmp/preview.json
python -m unittest discover -s tests -v
```

Žádný z kontrolních režimů nevytváří řídicí session. `--headless` umožňuje pouze
náhled a bez `--duration` končí po 10 sekundách. `--check-sensors` může zapnout
kamerový stream; nezapíná pohyb. `--no-enable-camera-stream` ponechá jeho stav.
`--duration N` v GUI ukončí pracovní vlákno po N sekundách, okno zůstane otevřené.

Python prostředí potřebuje kompatibilní torch + torchvision, numpy, OpenCV,
Pillow a systémový Tkinter. `--device auto` preferuje CUDA; `--device cpu` a
`--cpu-threads` jsou dostupné pro diagnostiku. Nová pipeline nepotřebuje
Genesis, SB3, MetaSim, teacher ani tréninkové demonstrace.

## Ověření 10. 11. 2026

- 15 offline testů: režimy, děliče, limity, potvrzené akce, GRU reset,
  stop během inference/aktivace, zastaralá data, výpadek kamery, retry uvolnění,
  dummy prsty obou rukou, IMU a kalibrace, bezztrátové video a nezávislý watchdog.
- Tk GUI: oba obrazy, 34 akcí, výběr režimu, start/stop a nahrávání s falešným
  workerem bez sítě či pohybu.
- Skutečný checkpoint: striktní načtení a inference, bez downloadu vah.
- Živý server: 29 q/dq, 14 virtuálních prstů, IMU, D455 640×360 a API pasu.
- Šestisekundový CUDA náhled s nahráváním: 590 inferencí, 590 snímků,
  průměr 99.2 Hz, průměrný cyklus přibližně 8.0 ms, bez chyb.

Řízení/motorové příkazy byly testované pouze s falešným serverem/adaptérem.
Při živém testu zůstal robot v zero torque a externí řízení vypnuté.
Reálný pohyb, fyzická shoda kalibrace a frekvence příkazů při aktivním řízení
nebyly tímto ověřeny. Reporty jsou v `validation/`.
