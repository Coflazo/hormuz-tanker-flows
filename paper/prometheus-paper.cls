% Prometheus Capital, Commodities Desk paper class. Build with LuaLaTeX and biber (latexmk does both).
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{prometheus-paper}[2026/12/20 Prometheus Capital desk paper]

\LoadClass[11pt,a4paper]{article}

\RequirePackage[a4paper,top=24mm,bottom=26mm,left=24mm,right=24mm,headsep=8mm,footskip=12mm]{geometry}
\RequirePackage{fontspec}
\RequirePackage{unicode-math}
\RequirePackage{microtype}
\RequirePackage[dvipsnames]{xcolor}
\RequirePackage{graphicx}
\RequirePackage{amsmath,mathtools}
\RequirePackage{booktabs,threeparttable,tabularx}
\RequirePackage[detect-all,group-separator={,}]{siunitx}
\RequirePackage{float}
\RequirePackage[font=small,labelfont={bf,color=pcred},labelsep=period,skip=6pt]{caption}
\RequirePackage{subcaption}
\RequirePackage{enumitem}
\RequirePackage{titlesec}
\RequirePackage{fancyhdr}
\RequirePackage{listings}
\RequirePackage{tikz}
\usetikzlibrary{arrows.meta,positioning,shapes.geometric,fit,calc}
\RequirePackage[style=authoryear,maxcitenames=2,maxbibnames=10,uniquename=false,uniquelist=false,backend=biber,doi=true,url=false]{biblatex}
\RequirePackage[hidelinks]{hyperref}
\AtEveryBibitem{\clearfield{issn}\clearfield{month}\clearfield{isbn}}

% ---------- Palette, from prometheuscapital.nl and the desk deck ----------
\definecolor{pcred}{HTML}{70001E}
\definecolor{pcwine}{HTML}{3E0212}
\definecolor{pcink}{HTML}{1C1416}
\definecolor{pcwarm}{HTML}{6B5E60}
\definecolor{pcgrey}{HTML}{756F6F}
\definecolor{pcrose}{HTML}{D9BFC2}
\definecolor{pclight}{HTML}{E4E0DE}
\definecolor{pcpaper}{HTML}{FAF7F4}
\definecolor{pcblue}{HTML}{002B8F}
\definecolor{pcsky}{HTML}{125EE3}
\color{pcink}
\hypersetup{colorlinks=true,linkcolor=pcred,citecolor=pcred,urlcolor=pcblue}

% ---------- Type: Geist for text, Libre Baskerville for headings, both shipped in fonts/ ----------
\setmainfont{Geist}[Path=fonts/,Extension=.otf,UprightFont=*-Regular,ItalicFont=*-Italic,
  BoldFont=*-SemiBold,BoldItalicFont=*-BoldItalic,Numbers=Lining]
\setsansfont{Geist}[Path=fonts/,Extension=.otf,UprightFont=*-Regular,ItalicFont=*-Italic,
  BoldFont=*-SemiBold,BoldItalicFont=*-BoldItalic]
\setmonofont{GeistMono}[Path=fonts/,Extension=.otf,UprightFont=*-Regular,BoldFont=*-Medium,Scale=0.88]
\newfontfamily\headfont{LibreBaskerville}[Path=fonts/,Extension=.ttf,UprightFont=*-Regular,
  BoldFont=*-Bold,ItalicFont=*-Italic]
\setmathfont{Latin Modern Math}
\linespread{1.12}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.55\baselineskip}

% ---------- Headings ----------
\titleformat{\section}{\headfont\Large\bfseries\color{pcink}}{\color{pcred}\thesection}{0.8em}{}
\titleformat{\subsection}{\headfont\large\color{pcink}}{\color{pcred}\thesubsection}{0.7em}{}
\titleformat{\subsubsection}{\sffamily\bfseries\color{pcwarm}}{\thesubsubsection}{0.6em}{}
\titlespacing*{\section}{0pt}{1.6\baselineskip}{0.5\baselineskip}
\titlespacing*{\subsection}{0pt}{1.1\baselineskip}{0.3\baselineskip}

% ---------- Running head and foot ----------
\newcommand{\@shorttitle}{}
\newcommand{\shorttitle}[1]{\renewcommand{\@shorttitle}{#1}}
\pagestyle{fancy}
\fancyhf{}
\renewcommand{\headrulewidth}{0pt}
\fancyhead[L]{\footnotesize\color{pcwarm}Prometheus Capital \textbar\ Commodities Desk}
\fancyhead[R]{\footnotesize\color{pcwarm}\@shorttitle}
\fancyfoot[L]{\footnotesize\color{pcwarm}Not investment advice. For research and education.}
\fancyfoot[R]{\footnotesize\color{pcred}\thepage}
\fancypagestyle{plain}{\fancyhf{}\fancyfoot[R]{\footnotesize\color{pcred}\thepage}}

% ---------- Title block ----------
\newcommand{\@kicker}{Commodities Desk \textbar\ Monthly Paper}
\newcommand{\kicker}[1]{\renewcommand{\@kicker}{#1}}
\newcommand{\@role}{}
\newcommand{\role}[1]{\renewcommand{\@role}{#1}}
\newcommand{\@factbox}{}
\newcommand{\factbox}[1]{\renewcommand{\@factbox}{#1}}
\renewcommand{\maketitle}{%
  \thispagestyle{plain}%
  \noindent
  \begin{minipage}[c]{0.5\textwidth}\includegraphics[height=24mm]{logos/prometheus-capital.jpg}\end{minipage}%
  \begin{minipage}[c]{0.5\textwidth}\raggedleft\includegraphics[width=62mm]{logos/uva.pdf}\end{minipage}\par
  \vspace{9mm}
  {\sffamily\small\bfseries\color{pcred}\MakeUppercase{\@kicker}}\par\vspace{2mm}
  {\headfont\fontsize{22}{28}\selectfont\color{pcink}\@title\par}\vspace{4mm}
  {\large\@author}\ifx\@role\empty\else{\color{pcwarm}\ \textbar\ \@role}\fi\par
  {\color{pcwarm}\@date}\par
  \ifx\@factbox\empty\else
    \vspace{5mm}\noindent\colorbox{pcpaper}{\parbox{\dimexpr\textwidth-2\fboxsep}{\small\@factbox}}\par
  \fi
  \vspace{4mm}}

% ---------- Abstract, key points and the AI disclosure ----------
\renewenvironment{abstract}{\par\noindent{\headfont\bfseries\color{pcred}Summary}\par\vspace{1mm}}{\par}
\newenvironment{keypoints}{\begin{itemize}[leftmargin=1.2em,itemsep=2pt,label={\color{pcred}\textbullet}]}{\end{itemize}}
\newcommand{\aidisclosure}[1]{\par\vspace{2mm}\noindent{\small\color{pcwarm}\textbf{Use of AI tools.} #1}\par}
\setlist[itemize]{leftmargin=1.2em,itemsep=1pt,label={\color{pcred}\textbullet}}
\setlist[enumerate]{leftmargin=1.5em,itemsep=1pt}

% ---------- Code ----------
\lstset{basicstyle=\ttfamily\footnotesize,columns=fullflexible,keepspaces=true,breaklines=true,
  frame=none,backgroundcolor=\color{pcpaper},xleftmargin=4pt,xrightmargin=4pt,aboveskip=8pt,belowskip=8pt,
  keywordstyle=\color{pcred}\bfseries,commentstyle=\color{pcwarm},stringstyle=\color{pcblue},
  numbers=left,numberstyle=\tiny\color{pcgrey},numbersep=6pt,showstringspaces=false}

% ---------- Tables and figures ----------
\setlength{\aboverulesep}{2pt}
\setlength{\belowrulesep}{2pt}
\renewcommand{\arraystretch}{1.12}
\newcommand{\source}[1]{\par\vspace{2pt}{\footnotesize\color{pcwarm}Source: #1}}

% ---------- TikZ styles for pipeline diagrams ----------
\tikzset{
  pcbox/.style={draw=pcred,line width=0.6pt,rounded corners=2pt,fill=pcpaper,align=center,
    font=\sffamily\footnotesize,inner sep=5pt,minimum height=9mm,text width=26mm},
  pcdata/.style={pcbox,draw=pcwarm,fill=white},
  pcarrow/.style={-{Stealth[length=2.2mm]},line width=0.6pt,color=pcwarm},
}

\endinput
