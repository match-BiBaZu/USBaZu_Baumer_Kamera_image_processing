# BiBaZu · Baumer-Kamera und Winkelmessung

Desktop-GUI für Baumer USB3-Vision- und GigE-Kameras: Livebild mit Kontur, orientiertem
Rechteck (OBB) und Hauptachse, Winkel gegenüber der Rutsche, verlustlose
Durchlaufaufzeichnung, Einzelbildkontrolle, Zeitlupe und Messwerte als CSV.
Es werden keine trainierten Modelle oder Trainingsdaten benötigt.

Die GUI bietet außerdem eine lokale API für Live-Messwerte und einmalige,
zugeordnete AutoTune-Aufnahmen. Installation, Sitzungen und Endpunkte sind in
[Kamera-API v1](docs/api.md) beschrieben.

## Start unter Windows

Auf diesem PC ist eine eigene Python-Umgebung im Repository eingerichtet.
`Start.cmd` öffnet die GUI; `Start.cmd -Demo` startet die synthetische Demo.

Der Button **English / Deutsch** oben rechts schaltet die Sprache direkt im
laufenden Fenster um. Auswahl, Messreferenz und Aufnahme bleiben erhalten.
Die Sprache wird für den nächsten Start gespeichert, auch im Demo-Modus.
Mit `bibazu-vision --language en` bzw. `--language de` kann sie beim Start
vorgegeben werden. Beschriftungen, Statusmeldungen, Log und Dialoge sind übersetzt;
Messdateien und Kamera-Parameter verwenden weiterhin ihre ursprünglichen Werte.

Für einen neuen Rechner Python 3.11+ und die **Baumer USB/GigE GenTL-Producer**
(64 Bit passend zu Python, beispielsweise mit Baumer Camera Explorer) installieren:

```powershell
./Setup.ps1
./Start.ps1
# Ohne Hardware:
./Start.ps1 -Demo
```

Alternativ mit uv:

```powershell
uv sync --extra dev
uv run bibazu-vision
uv run bibazu-vision --demo
```

Der Camera Explorer muss die Kamera freigeben, bevor die GUI sie öffnet.
Beim Verbinden werden Belichtung, Bildrate und Triggerkonfiguration nur temporär
gesetzt und beim regulären Trennen wiederhergestellt. Es werden keine UserSets
dauerhaft in der Kamera gespeichert. Ein Prozessabbruch kann die Wiederherstellung
verhindern; dann die gewünschten Einstellungen im Explorer erneut setzen.

## Kamera auswählen und wechseln

Unter **Live & Erkennung → Kamera → Kameraprofil** stehen zwei Kameras bereit:

| Profil | GenTL-Producer | Seriennummer |
| --- | --- | --- |
| Kleine USB-Kamera (VCXU-02C) | `bgapi2_usb.cti` | Bisheriger Wert; bei genau einer USB-Kamera optional |
| VLXT-28M.I | `bgapi2_gige.cti` | `700006383255` |

Beide Producer liegen auf diesem Rechner unter `C:\Program Files\Baumer Camera Explorer`.
CTI-Pfad und Seriennummer bleiben manuell bearbeitbar, solange keine Kamera verbunden ist.
Beim ersten Start nach der Erweiterung ist die VLXT vorausgewählt; danach wird die letzte
Auswahl gespeichert. Die Kamera wird erst mit **Verbinden** geöffnet.

Zum Wechseln **Trennen** wählen, das Ende der Speicherung abwarten, das andere Profil
auswählen und **Verbinden** wählen. Während Verbindung und Trennung sind Profil und
Verbindungsfelder gesperrt. Eine fehlende Zielkamera wird gemeldet.

Belichtung, FPS, Trigger, Erkennung, Messbereich, Rutschenwinkel, Nullpunkt und
Aufnahmeeinstellungen werden je Profil gespeichert. Sprache und Ausgabeordner gelten
für beide Profile. Die bisherigen Einstellungen werden automatisch ins USB-Profil
übernommen. Dessen Hintergrund bleibt unter `data/camera/background.png`; die VLXT
verwendet `data/camera_vlxt_700006383255/background.png`. Alte Durchläufe bleiben erreichbar.
Profilwechsel setzen Livebild und Bild-/Messhistorie zurück; eine geöffnete Auswertung
bleibt erhalten. Im Demo-Modus werden die Kameraprofile nicht überschrieben.

**Kameraseitig oben/unten beschneiden:** Unter **Kamera** geben **Kamera: oben
abschneiden** und **Kamera: unten abschneiden** die zu entfernenden Sensorzeilen
an. Die Werte werden beim Verbinden über `OffsetY` und `Height` gesetzt; während
einer Verbindung sind sie gesperrt. Die Bildbreite bleibt unverändert. Die Kamera
liefert nur den verbleibenden Ausschnitt, auch in Originalaufnahmen. Bei 1920×1464
und je 200 Pixeln oben/unten bleiben 1920×1064 Pixel, also rund 27 % weniger
Bilddaten. Die Kamera-Inkremente werden berücksichtigt; die tatsächlich entfernten
Zeilen stehen im Protokoll. Beim regulären Trennen werden die vorherigen
Hardwarewerte wiederhergestellt. Wiederholtes Verbinden mit demselben Beschnitt
bezieht sich auf den vollen Sensorbereich und beschneidet nicht erneut kumulativ.
Automatische Belichtungs- und Verstärkungsregelungen werden vor dem Abfragen der
ROI-Grenzen temporär deaktiviert, da ihre Messbereiche sonst die Mindestbildhöhe
auf das volle Bild festlegen können. Beim Trennen werden zuerst Bildausschnitt
und Automatik-Messbereiche und anschließend die ursprünglichen Automatikmodi
wiederhergestellt.

Die Beschnittwerte werden je Kameraprofil separat in `data/camera_roi_settings.json`
gespeichert. Ein Hintergrund, dessen gespeicherter Ausschnitt die neue Ansicht
vollständig abdeckt, wird passend zugeschnitten. Neu aufgenommene Hintergründe
erhalten eine `background.json` mit Bildposition und Prüfsumme, damit gleich große
Bilder mit unterschiedlichen Positionen nicht verwechselt werden. Ein unpassender
Hintergrund wird mit Hinweis übersprungen. Der Software-Messbereich wird anhand
seiner gespeicherten Bildposition verschoben und nötigenfalls begrenzt; danach im
Livebild prüfen, ob das komplette Bauteil einschließlich Drehung hineinpasst.

Passt ein gespeicherter Hintergrund nicht zur aktuellen Kameraauflösung, wird er
mit einem Hinweis im Protokoll übersprungen. Die Verbindung und das Livebild bleiben
aktiv; zunächst gilt die absolute Helligkeitsschwelle. Bei leerer Rutsche einen neuen
Hintergrund aufnehmen. Die bisherige Hintergrunddatei bleibt bis zum Ersetzen oder
Entfernen erhalten.

Die VLXT startet mit **1.000 µs, 200 FPS Sollwert und Livebetrieb**. Ihr Pixelformat wird
temporär auf `Mono8` gesetzt und beim Trennen wiederhergestellt. Hintergrund, Messbereich
und Nullreferenz für diese Kamera neu einrichten. Die tatsächlich erreichte Bildrate
hängt von Netzwerkanbindung, Kameraeinstellungen und Verarbeitung ab; 200 FPS sind
ein Sollwert. Vor dem ersten Verbinden die VLXT im Camera Explorer auf Erreichbarkeit
prüfen und dort anschließend freigeben. Triggereingang und Verkabelung für die VLXT
gesondert prüfen.

**Belichtung und Bildrate ohne Trennen ändern:** Bei verbundener Kamera die
Belichtungszeit und/oder gewünschte Bildrate bearbeiten und **Kameraeinstellungen
anwenden** wählen. Beide Werte werden gemeinsam gesetzt; die Bilderfassung pausiert
kurz, die Kamera bleibt verbunden. Der Button ist verfügbar, wenn die Aufzeichnung
beendet und nicht scharfgeschaltet ist, kein Speichervorgang und kein AutoTune-Versuch
läuft. Im Demo-Modus ist er deaktiviert. Das Log zeigt die zurückgelesene Belichtung
und den Bildrate-Sollwert; die tatsächlich erreichten FPS stehen in der Liveanzeige.
Ein abgelehnter Wert wird gemeldet und die bisherigen Einstellungen werden
wiederhergestellt. Andere Kameraeinstellungen (z. B. Trigger oder Kamerabetrieb)
werden weiterhin beim Verbinden gesetzt. Nach einer Belichtungsänderung einen
vorhandenen Hintergrund bei **leerer Rutsche** neu aufnehmen.

## Drei Arbeitsbereiche

Die Oberfläche trennt die Aufgaben in drei Reiter mit jeweils eigener Seitenleiste:

| Reiter | Inhalt |
| --- | --- |
| **Live & Erkennung** | Livebild, Winkel, Qualität und durchsuchbare Bildhistorie; rechts Erkennung, Referenz und Kameraeinstellungen. |
| **Durchläufe aufnehmen** | Aktuelles Kamerabild und aktueller Winkel, Startmodus, Aufnahmeaktionen, Speicherordner und Aufnahmestatus. |
| **Auswertung** | Gespeicherte Durchläufe auswählen, Bilder und zugehörige Winkel prüfen, Zeitlupe sowie CSV- und Standbildexport. |

**Verbinden**, **Trennen**, **Demo** und die Sprachumschaltung stehen auf allen
Seiten oben bereit. Die Statuszeile unten zeigt den Aufnahmestatus auch dann,
wenn gerade eine andere Seite geöffnet ist. **Protokoll & Details** blendet
Meldungen, Frame-ID, Bildlücken und Verarbeitungsdauer ein.

Unter dem Livebild schalten **Kontur**, **OBB** und **Messachse** die Markierungen
einzeln ein und aus. Aktive Buttons sind blau hinterlegt. Kontur umfasst die grüne
Segmentierungsfläche; Messachse umfasst die Bauteilachse und die Rutschenreferenz.
Die Auswahl gilt auch für die Aufnahmevorschau. Alle drei ausgeschaltet zeigen das
Originalbild. Die Schalter verändern die Darstellung; die Winkelberechnung und
gespeicherten Originalbilder verwenden weiterhin die unveränderten Kamerabilder.
Historische Vorschaubilder behalten ihre damaligen Markierungen.

Unter **Vorschau & Bildhistorie** auf der Live-Seite lassen sich **Livebild anzeigen**
und **Bilder für Zeitleiste** getrennt begrenzen oder ausschalten. Als sparsamer
Start eignen sich beispielsweise 20 FPS Anzeige und 5 FPS Bildhistorie oder eine
ausgeschaltete Bildhistorie. Die Einstellungen werden global für beide Kameras
gespeichert. Bestehende Installationen behalten zunächst 60 FPS Anzeige und alle
verfügbaren Vorschaubilder. Die Winkelkurve und API behalten unabhängig davon alle
berechneten Messwerte. Die Auswahl verringert nur die Anzahl temporärer Bilder;
für eine zeitlich dichte Flip-Auswertung eine Originalaufnahme starten und im
Reiter **Auswertung** öffnen.
Während eines externen AutoTune-Versuchs gelten für Anzeige und Bildhistorie
zusätzlich Obergrenzen von 20 bzw. 5 FPS. Danach gelten wieder die eingestellten
Raten. Kameramesswerte und Prüfvideo werden mit der Erfassungsrate verarbeitet.

**Zeitlücke** legt die maximale Zeit zwischen zwei
Messwerten für eine zusammenhängende Kurve fest (Standard 100 ms, einstellbar
zwischen 10 und 1000 ms). Die Einstellung wird vor dem Verbinden gewählt und
ändert weder Winkelwerte noch Aufnahmegeschwindigkeit. Fehlende Bild-IDs,
ungültige Winkel, geänderte Messreferenzen und Pufferüberläufe bleiben unabhängig
von dieser Grenze Unterbrechungen. Ein höherer Wert rekonstruiert keine Bewegung
zwischen fehlenden Bildern. Der Tooltip nennt die für den jeweiligen Messpunkt
tatsächlich verwendete Zeitgrenze.

Die Segmentierung behält pro Messbild nur ihre kleine Maske in der gewählten
Verarbeitungsauflösung. Erst wenn ein Vorschaubild mit eingeschalteter **Kontur**
benötigt wird, wird die Maske im Messbereich vergrößert und die grüne Fläche
gezeichnet. OBB und Messachse benötigen diese Vergrößerung nicht. Originalbilder,
Winkelberechnung, API und Aufzeichnung verwenden weiterhin dieselben Kameradaten.

OpenCV startet standardmäßig mit **vier Rechenthreads**, bevor Kamera-, Vorschau-
oder Schreibthreads anlaufen. Damit wird die bisherige automatische Ausweitung
auf alle verfügbaren CPU-Threads begrenzt. Auf anderen Rechnern lässt sich das
beim Start vergleichen, beispielsweise `./Start.ps1 -OpenCvThreads 2` oder
`bibazu-vision --opencv-threads 2`. Alternativ setzt die Umgebungsvariable
`BIBAZU_OPENCV_THREADS` den Wert; ein explizites Startargument hat Vorrang. Es muss
eine positive ganze Zahl sein. Die tatsächliche Zahl steht im Protokoll.
Während einer laufenden Verbindung wird die globale Einstellung nicht geändert.

`scripts/benchmark_processing.py --help` beschreibt einen Kamera-unabhängigen
Vergleich mit gespeicherten Bildern, optionalem Hintergrund und einer JSON-Datei
mit Erkennungseinstellungen. Er vergleicht 1, 2, 4 und die OpenCV-Standardzahl an
Threads und schreibt die Messzeiten als JSON. Gemessen werden Bildverarbeitung
und optionale Markierungen; Kameraübertragung, Qt-Anzeige, JPEG und Festplatte
sind nicht enthalten. Eine niedrigere Rechenzeit garantiert daher nicht denselben
Faktor bei den tatsächlich erreichten Kamera-FPS.

Auf der Live-Seite ist **Erkennung & Referenz** zunächst geöffnet. **Kamera**
und **Weitere Erkennungseinstellungen** sind eingeklappt. Dort befinden sich
unter anderem Belichtung, Bildrate, Triggerkonfiguration, Verarbeitungsauflösung
und Randprüfung. Die Aufnahmeseite bietet ihre selten benötigten Parameter unter
**Weitere Aufnahmeeinstellungen** an. Ein-/Ausklappen verändert keine Einstellungen;
die Auswahl bleibt während der Sitzung erhalten.

Eine historische Auswahl auf der Live-Seite beeinflusst die aktuelle Anzeige
auf der Aufnahmeseite nicht. Beim Wechseln der Reiter laufen Messung, Historie
und Aufzeichnung weiter. Nach dem Speichern bleibt die aktuelle Seite geöffnet;
**In Auswertung öffnen** lädt den letzten gespeicherten Durchlauf gezielt.
Eine bereits geöffnete Auswertung wird durch neue Aufnahmen nicht ersetzt.

## Erster Versuch mit liegendem Bauteil

1. Unter **Kamera → Kameraprofil** die gewünschte Kamera auswählen und verbinden.
2. Einen Messbereich wählen: zwei gegenüberliegende Ecken im Livebild anklicken.
   Nur die tatsächlich durchfahrene Rutsche einschließen; Randstrukturen auslassen.
3. Das Bauteil kurz entfernen und **Leere Rutsche als Hintergrund aufnehmen**
   wählen. Dieses Referenzbild bleibt fest. Kamera, Rutsche, Fokus und Beleuchtung
   danach unverändert lassen. Ein liegendes Bauteil im Hintergrundbild würde
   anschließend herausgerechnet.
4. Bauteil wieder auflegen. Die Differenzschwelle so einstellen, dass die grüne
   Kontur und das OBB zum Bauteil passen. Die Hintergrundlöcher werden durch die
   feste Referenz weitgehend ausgeblendet.
5. **Rutsche markieren**: zwei Punkte entlang ihrer Richtung wählen.
6. **Liegendes Bauteil = 0°** wählen. Jetzt sollte das ruhende Teil ungefähr 0°
   anzeigen. Dieser Offset berücksichtigt, dass die Hauptachse eines unregelmäßigen
   Teils nicht parallel zu seiner Auflagefläche sein muss. Nach Teilewechsel,
   Methodenwechsel OBB/PCA oder anderer Ruhelage erneut nullen.

Ohne Hintergrundbild ist eine einstellbare Dunkel/Hell-Segmentierung vorhanden.
Bei einem gelochten Metallhintergrund ist dieser Einstieg erheblich weniger robust.
Die Hauptachse wird bei annähernd quadratischen oder runden Silhouetten als
uneindeutig markiert; dann erscheint kein scheinpräziser Winkel.

Das lokale Startprofil verwendet aktuell PCA. Beim statischen Bauteil ergab eine
separate Aufnahme mit 64 Frames etwa −0,026° bis +0,069° gegenüber der Ruhe-Referenz.
Die alte OBB-Achse wechselte stärker zwischen äußersten Konturpunkten.
Diese Wiederholbarkeit ersetzt keine Prüfung der Winkelgenauigkeit bei Bewegung.

**Für den nächsten Versuch vorgemerkt (14.10.2026):** Das Bauteil kann aktuell
nicht entfernt werden. Deshalb ist noch kein leeres Hintergrundbild vorhanden.
Sobald die Rutsche frei ist, bei unverändertem Kamerabild und gleicher Beleuchtung
die Hintergrundaufnahme nachholen, Kontur prüfen und das wieder aufgelegte Teil
erneut auf 0° setzen. Das aktuelle Bild mit Bauteil darf nicht als Hintergrund
aufgenommen werden.

## Messbedeutung und Geschwindigkeit

Die Messung ist eine **Rotation in der Bildebene**. Positive Werte bedeuten gegen
den Uhrzeigersinn, Wertebereich −90° bis +90° (ungerichtete Achse modulo 180°).
Eine halbe Umdrehung ist anhand der Achse nicht unterscheidbar. Es werden keine
3D-Höhe oder verdeckte räumliche Kippwinkel bestimmt. Bei Randkontakt/abgeschnittenen
Teilen wird kein gültiger Winkel ausgegeben. Die angezeigte Qualität ist ein geometrisches
Heuristikmaß, keine kalibrierte Winkelunsicherheit.

Unter **Weitere Erkennungseinstellungen** können Auslaufseite und Auslauf-Sicherheitszone
je Kamera eingestellt werden. Die VLXT verwendet standardmäßig den linken Auslauf mit
5 % der Messbereichsbreite (orange Linie); 0 % deaktiviert die zusätzliche Prüfung.
Im doppelten Abstand zur Sicherheitszone kann ein Abfall der Konturfläche unter 25 %
der zuvor beobachteten Fläche die Auslaufsperre ebenfalls auslösen. Winkel bleiben dann
bis zum nächsten Bauteil ungültig. Kontur und Bounding Box bleiben zur Kontrolle sichtbar.
Die Sperre wird in den Messdaten als `exit_guarded` gespeichert. Der Schalter
**Randprüfung deaktivieren** schaltet auch die zusätzliche Auslaufprüfung ab.

Aufnahme und Verarbeitung laufen in einem eigenen Thread. Die Oberfläche zeigt
nur das jeweils neueste Bild mit etwa 60 Hz (präziser 17-ms-Takt); erfasste Bilder werden während
einer Aufzeichnung unabhängig davon verarbeitet und behalten. Vorschauauslassungen
sind daher kein Aufnahmeverlust. Frame-ID-Lücken werden angezeigt und pro Clip
gezählt, soweit die Kamera echte Frame-IDs liefert. Jeder gespeicherte Frame hat
einen monotonen **Host-Abrufzeitstempel**; das ist kein Exposure-Hardwarezeitstempel.

ROI und halbe/viertel Verarbeitungsauflösung senken die CPU-Last, während die
Aufzeichnung Originalbilder behält. Für schnelle Bauteile kurze Belichtungszeit
und passende Beleuchtung verwenden. Kamera-FPS, USB-Transfer, Verarbeitung und
Speicherbudget müssen gemeinsam ausreichen. Die GUI zeigt gemessene Abruf-FPS
und Verarbeitungsdauer. Ein größerer FPS-Sollwert garantiert diesen Durchsatz nicht.

## Winkelverlauf und Bildhistorie

Unter dem Livebild sind die letzten **zehn Minuten Kameramesswerte** durchsuchbar.
Mit dem horizontalen Scrollbalken oder dem Mausrad im Diagramm vor- und
zurückblättern. **Sichtbarer Zeitraum** wählt einen Ausschnitt von 1, 5, 10, 30,
60 oder 600 Sekunden. Nach dem Zurückscrollen bleibt der Ausschnitt stehen.

Ein Klick im Diagramm rastet zum nächstgelegenen vorhandenen Vorschauframe ein und
zeigt seinen Winkel sowie das damalige Vorschaubild im großen Bildbereich.
**Historie** und die Zeit seit Verbindungsbeginn kennzeichnen diese Ansicht;
Kamera, Messung und Aufzeichnung laufen weiter. **Live** zeigt sofort wieder
das aktuelle Bild und lässt das Diagramm den neuesten Werten folgen. Die Auswahl
von ROI oder Rutschenkante schaltet ebenfalls zuerst zurück zum Livebild.
Fehlende Winkel werden als Lücken und als **Kein gültiger Winkel** angezeigt.

Die Bildhistorie verwendet JPEG-Vorschaubilder (Qualität 85, längste Seite maximal
960 Pixel) einschließlich der damals eingeschalteten Messmarkierungen. Ihre
Speicherung und das Laden erfolgen im Hintergrund in einem temporären Ordner
unter Windows `%TEMP%/usbazu-preview-*`. Die JPEGs liegen auf dem Datenträger.
Die Bilder sind auf zehn Minuten und zusätzlich **2 GiB** begrenzt. Bei erreichtem
Speicherlimit werden die ältesten Bilder gelöscht. Bei überlasteter
Schreibwarteschlange oder Dateifehlern bleiben die
Winkelwerte verfügbar; betroffene Bilder erscheinen als **nicht verfügbar**.
Ein nach Alter geordneter Index vermeidet das Durchsuchen der gesamten Dateiliste
bei jedem Bild. Die automatische Bereinigung löscht höchstens acht Dateien pro
Durchlauf; größere Rückstände werden in weiteren kleinen Portionen abgearbeitet.
Abgelaufene Bilder sind dabei sofort nicht mehr auswählbar. Reicht der freie Platz
nach dieser Portion noch nicht, wird das neue Vorschaubild ausgelassen, statt die
Bereinigung für eine lange Löschschleife zu blockieren. Originalaufnahmen und
Winkelmesswerte werden durch diese Begrenzung nicht ausgedünnt.
Die reine Indexverwaltung lässt sich mit
`python scripts/benchmark_history.py` bei unterschiedlichen History-Längen vergleichen;
dieser Vergleich misst weder JPEG-Komprimierung noch Datenträger oder Kamera-FPS.
Die Zeitangaben sind Host-Abrufzeiten, keine Belichtungszeitstempel. Die Bildhistorie
übernimmt die eingestellte Zahl an Vorschaubildern (höchstens etwa 60 pro Sekunde).
Die Kurve verwendet unabhängig davon alle verarbeiteten Kameramesswerte;
ausgelassene Vorschauframes bedeuten
deshalb keinen Verlust von Kurvenwerten. Für Originalbilder die
Durchlaufaufzeichnung verwenden.

Die Kurve zeigt einen **fortlaufenden Achswinkel**: Übergänge von −90° nach +90°
werden anhand der kürzesten Achswinkeldifferenz fortgeführt. Ein Flip kann so von
0° nach −180° verlaufen. Die große Winkelanzeige auf der Live-Seite zeigt diesen
fortlaufenden Winkel, auch bei einer historischen Auswahl. Der ursprüngliche
Messwinkel von −90° bis +90° steht klein in der Zeile darunter. Beide Werte gehören
zum selben Kamerabild; fehlt die zugehörige Fortführung, erscheint groß **— °**.
API, CSV sowie die Aufnahme- und Auswertungsseite behalten den ursprünglichen Messwinkel.
Die Fortführung ist eine Darstellung anhand zeitlicher Kontinuität und kein
bestätigter Flipzähler; Messwerte werden weder gemittelt noch ergänzt.

Ungültige Messwerte sind gelblich markiert; Daten-, Zeit- und Konfigurationslücken
grau. Ein Tooltip nennt Originalwinkel, fortlaufenden Winkel und den vorhandenen
Lückengrund: fehlender geeigneter Umriss, uneindeutige Achse, Randkontakt oder
Datenunterbrechung. Bei ungültigen Werten, fehlenden Frame-IDs, Pufferüberlauf,
mehr als der eingestellten Zeitgrenze Abstand, einem genau um 90° uneindeutigen Schritt oder geänderter
Messkonfiguration beginnt ein neuer Abschnitt beim nächsten gültigen Originalwinkel.
Es wird keine Drehung über eine solche Unterbrechung hinweg angenommen.

**Protokoll & Details** unterscheidet Messrate, Vorschaurate, Anteil gültiger Winkel,
Kamera-ID-Lücken, Messpufferüberläufe und vorhandene Messwerte ohne Vorschauframe.
Die Rate und Gültigkeit beziehen sich auf die letzte Sekunde; Überläufe und Werte
ohne Vorschau werden seit Verbindungsbeginn gezählt. Bei langen Zeitfenstern
behält die Zeichnung die tatsächlichen Minima und Maxima je Bildschirmspalte;
die vollständigen Messpunkte bleiben im Historienpuffer.

Mit **History löschen** neben **Live** werden die bisherige lokale Winkelkurve und
die History-Bilder gelöscht und die Anzeige kehrt zum Livebild zurück. Bei laufender
Kamera werden anschließend neue History-Bilder gesammelt. Kamera, gestartete
Aufzeichnungen, API-Messwerte und gespeicherte Originalaufnahmen bleiben erhalten.

Während die Verbindung läuft, werden Bilder und Kurvenwerte älter als zehn Minuten
fortlaufend entfernt. Nach dem Trennen bleibt die Historie betrachtbar; ihre
Altersbereinigung pausiert. Eine neue Verbindung beginnt eine neue Historie und
entfernt den bisherigen temporären Bildordner. Auch **History löschen** und ein
reguläres Programmende entfernen den bisherigen Ordner im Hintergrund.
Nach einem Absturz oder erzwungenem Beenden können temporäre Dateien zurückbleiben;
auch Dateisperren können das Löschen verhindern. Gespeicherte Originalaufnahmen und
Referenzhintergründe werden durch diese Bereinigung nicht gelöscht.

## Lichtschranke und Aufzeichnung

Die Aufnahme wird zuerst scharfgeschaltet. Verfügbare Starts:

- **Bewegung**: Start bei sichtbarer Änderung, mit kurzem Vorlauf.
- **Lichtschranke**: Start bei einem vom Kameraadapter gemeldeten Eingangssignal.
- **Manuell**: über den Auslöseknopf.

Kamerabetriebsarten sind getrennt vom Aufzeichnungsstart:

- **Live + Eingang beobachten**: kontinuierliches Bild. Ein freier kamerainterner
  Hardwarezähler zählt die Lichtschrankenflanken; sein Wert wird zwischen den
  Frames gelesen. Damit bleibt auch ein zwischen den Abfragen beendeter kurzer
  Impuls erkennbar. Auf der VCXU-02C wurde diese Konfiguration mit `Counter1`
  und automatischer Rücksetzung bei 65535 tatsächlich geöffnet und anschließend
  vollständig zurückgesetzt. Ein realer Lichtschrankenimpuls muss noch geprüft werden.
  Fehlt ein sicher nutzbarer Zähler, erfolgt ein ausdrücklich gemeldeter Rückfall
  auf `LineStatus`-Polling, das kurze Impulse verpassen kann.
- **Hardware startet Bildfolge**: benötigt kameraseitiges `AcquisitionStart` als
  TriggerSelector. Nach dem Signal läuft eine Bildfolge; nach abgeschlossenem
  Durchlauf wird neu scharfgeschaltet. Nicht unterstützte Modelle melden einen Fehler.
- **Hardware: Einzelbild pro Impuls**: `FrameStart`; ein Signal ergibt ein Bild.
  Diese Betriebsart kann mit nur einem Lichtschrankenimpuls keinen kompletten
  Durchlauf filmen. Sie dient der Einzelbilddiagnose.

Ein einzelner `FrameStart`-Impuls ist keine Bildfolge. Ein Burst-/Sequencer-Modus
ist je Kameramodell gesondert zu konfigurieren und wird hier nicht vorausgesetzt.
Die angeschlossene VCXU-02C bietet tatsächlich nur `FrameStart`; der Modus
`Hardware startet Bildfolge` wird für dieses Gerät daher abgelehnt. Für eine
Durchfahrt **Live + Eingang beobachten**, Start **Lichtschranke** und Eingang
**Line0** wählen und scharfschalten. Die Polarität am echten Signal prüfen.
Siehe [Baumer Hardware-Trigger](https://www.baumer.com/us/en/service-support/technical-information-industrial-cameras/hardware-trigger/a/hardware-trigger-with-baumer-gapi)
und [Baumer: mehrere Bilder pro Trigger](https://www.baumer.com/in/en/service-support/technical-information-industrial-cameras/capture-3-images-with-one-trigger/a/baumer-gapi-sequencer-vcxg-multiple-acquisitions-on-one-incoming-trigger).

Nach dem Start wartet die Erfassung zuerst auf Bewegung. Ein Durchlauf endet
erst, wenn Bewegung stattgefunden hat, der Messbereich keine sichtbare Komponente
mehr enthält und die Nachlaufzeit ohne Bewegung abgelaufen ist. Ein liegengebliebenes
Teil beendet keinen erfolgreichen Durchlauf. Wartezeit, maximale Dauer und ein
gemeinsames RAM-Limit begrenzen alle Aufzeichnungen; Abbrüche und Überlast werden
im Manifest ausgewiesen. Die Bilddaten werden nach dem Durchlauf von einem
separaten Writer gespeichert. Währenddessen bleiben Erfassung und Vorschau aktiv.

**Zeitaufnahme per Knopfdruck:** Unter **Durchläufe aufnehmen** startet **1 Minute
aufnehmen** sofort eine einzelne 60-Sekunden-Aufnahme mit Originalbildern und
Winkeln. Die Kamera muss kontinuierlich im Modus **Live + Eingang beobachten**
arbeiten; eine automatische Durchlaufaufnahme muss zuvor beendet und entschärft
sein. Die Zeitaufnahme wartet nicht auf Bewegung und endet nicht, wenn das Bauteil
das Bild verlässt. Sie endet nach 60 Sekunden automatisch oder früher über
**Aufzeichnung beenden**. Ein Countdown und die Anzahl übernommener Originalbilder
werden angezeigt. Die üblichen Grenzen für Wartezeit und Durchlaufdauer gelten
hier nicht; das RAM-Limit begrenzt den Schreibpuffer. Originalbilder werden bereits
während der Minute verlustlos auf die Festplatte geschrieben. Ein voller Puffer
oder Schreibfehler wird gemeldet; eine wegen Überlast verkürzte Aufnahme ist als
abgebrochen markiert. Hintergrund und Messreferenz sind währenddessen gesperrt.

Die Zeitaufnahme verwendet jedes Bild, das die Erfassung tatsächlich an die
Verarbeitung liefert, auch bei ausgeschalteter oder langsamer Vorschau. Sie erhöht
die erreichte Kamerarate nicht; Bild-ID-Lücken bleiben im Manifest sichtbar.
Bei 1920×1464 Pixeln in Mono8 benötigen 60 Sekunden bei 30 FPS ungefähr 5 GB
Bilddaten, bei 200 FPS ungefähr 34 GB zuzüglich Dateiverwaltung. Nach Abschluss
steht der Clip wie ein Durchlauf in **Auswertung** bereit, einschließlich Zeitlupe
und CSV-Export. Ohne gestartete Aufzeichnung werden keine Originalclips gespeichert.

## Daten und Kontrolle

`data/camera`, `data/camera_vlxt_700006383255` und `data/demo` sind getrennt.
Einstellungen und Hintergrund bleiben
lokal und sind von Git ausgeschlossen. Ein Durchlauf-Ordner enthält ein Manifest,
Originalbilder als `.npy` und eine CSV mit Zeitstempeln, Frame-IDs und Winkeln.
Im Manifest stehen Endgrund, Abbrüche, fehlende Frames, Aufnahmeeinstellungen,
Kamera-Diagnose und Messreferenz. Ordner mit laufenden Schreibvorgängen sind verborgen;
erst ein vollständig geschriebener Durchlauf erscheint in der Liste.

Der Speicherordner für echte Durchläufe kann vor dem Verbinden gewählt werden,
beispielsweise auf einem Laufwerk mit mehr Platz. Hintergrund und Einstellungen
bleiben im lokalen Datenordner. Speicherfehler werden ausdrücklich angezeigt;
ein fehlgeschlagener Clip erscheint nicht als erfolgreich gespeicherter Durchlauf.

Doppelklick auf einen Durchlauf öffnet die Kontrolle. Zeitlupe, Schieberegler und
Einzelbildschritte verwenden gespeicherte Zeitstempel. Die beim Aufnehmen gemessene
Box und Achse werden eingezeichnet. CSV und Standbilder lassen sich exportieren.

## Diagnose und Entwicklung

```powershell
./.venv/Scripts/python.exe scripts/probe_camera.py --help
./.venv/Scripts/python.exe scripts/probe_camera.py --output .diagnostics/current_camera.png
./.venv/Scripts/python.exe -m pytest --basetemp .diagnostics/pytest
./.venv/Scripts/ruff.exe check src tests scripts
```

Für die Segmentierung werden OpenCV-Konturen, `minAreaRect` und flächenbasierte
PCA verwendet; siehe [OpenCV Konturmerkmale](https://docs.opencv.org/4.11.0/dd/d49/tutorial_py_contour_features.html).
Die Tests prüfen Winkel/Mehrdeutigkeit, feste Referenz, ROI, Aufzeichnungsablauf,
Speichergrenzen und Replay sowie die GUI mit einer synthetischen Kamera.

## Stand der Hardwareprüfung am 14.10.2026

Die angeschlossene **VCXU-02C** ist direkt über den
USB-Producer geöffnet und bei 640×480 geprüft. Das liegende längliche Bauteil
auf gelochter Rutsche wurde als Ruhe-0° kalibriert; die Liveanzeige ergab danach
etwa +0,03°. Das prüft die Kalibrierung, keine unabhängige Winkelgenauigkeit.
65 echte Bilder wurden manuell aufgezeichnet, gespeichert, als Replay geöffnet
und als CSV exportiert. Diese stationäre Aufnahme prüft noch keinen bewegten Durchlauf.

Beim Rohabruf mit 1000 µs Belichtung und 200 FPS Sollwert wurden 408 Frames in
2,003 s (etwa 204 FPS) ohne Frame-ID-Lücken abgerufen. Das Bild war dabei stark
unterbelichtet. Mit etwa 20331 µs liefert die Szene ein brauchbares Bild bei rund
50 FPS. Die Einzelbildverarbeitung am aktuellen Rohbild benötigte etwa 1,7 ms
Median (ROI, volle Verarbeitungsauflösung, ohne Erfassung/Overlay/GUI).
Der Hardwarezähler wurde mit kontinuierlicher Erfassung erfolgreich konfiguriert;
alle ursprünglichen Zählereinstellungen wurden nach Trennen geprüft zurückgesetzt.
Ein leeres Hintergrundbild, echte Lichtschrankenpulse und bewegte Durchläufe mit
passender Beleuchtung stehen noch aus.
