#property copyright "Forex AI project"
#property version   "1.00"
#property strict

// Read-only MT5 economic-calendar bridge.
// This Expert Advisor never sends, changes, or closes a trade.

input string IngestUrl         = "http://127.0.0.1:4000/v1/economic-events/ingest";
input string BridgeSecret      = "";       // Supply at attach time; never commit a real value.
input int    PollSeconds       = 30;
input int    RequestTimeoutMs  = 5000;
input string CountryCodeFilter = "";       // Optional ISO alpha-2 code, for example US.
input string CurrencyFilter    = "";       // Optional ISO currency code, for example USD.

const string CHECKPOINT_FILE = "ForexAiCalendarBridge.chk";

ulong g_change_id = 0;
bool  g_has_checkpoint = false;

//+------------------------------------------------------------------+
//| Expert initialization                                            |
//+------------------------------------------------------------------+
int OnInit()
  {
   if((bool)MQLInfoInteger(MQL_TESTER))
     {
      Print("Calendar bridge is disabled in Strategy Tester.");
      return(INIT_FAILED);
     }

   if(!IsSafeIngestUrl(IngestUrl))
     {
      Print("Calendar bridge URL must use HTTPS, or HTTP on localhost only.");
      return(INIT_PARAMETERS_INCORRECT);
     }

   if(StringLen(BridgeSecret)<24 || StringFind(BridgeSecret,"\r")>=0 || StringFind(BridgeSecret,"\n")>=0)
     {
      Print("Calendar bridge credential is missing or invalid. The value is never printed.");
      return(INIT_PARAMETERS_INCORRECT);
     }

   if(PollSeconds<10 || PollSeconds>3600 || RequestTimeoutMs<1000 || RequestTimeoutMs>30000)
     {
      Print("Calendar bridge polling/timeout parameters are outside their safe bounds.");
      return(INIT_PARAMETERS_INCORRECT);
     }

   g_has_checkpoint=LoadCheckpoint(g_change_id);
   if(!EventSetTimer(PollSeconds))
     {
      PrintFormat("Calendar bridge could not start its timer. MQL5 error=%d",GetLastError());
      return(INIT_FAILED);
     }

   Print(g_has_checkpoint
         ? "Calendar bridge started from its durable change checkpoint."
         : "Calendar bridge started without a checkpoint; first poll will establish a live-only checkpoint.");
   return(INIT_SUCCEEDED);
  }

//+------------------------------------------------------------------+
//| Expert deinitialization                                          |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
  {
   EventKillTimer();
  }

//+------------------------------------------------------------------+
//| This bridge deliberately has no tick/trading behavior            |
//+------------------------------------------------------------------+
void OnTick()
  {
  }

//+------------------------------------------------------------------+
//| Poll only incremental changes from the terminal calendar         |
//+------------------------------------------------------------------+
void OnTimer()
  {
   MqlCalendarValue values[];
   ulong next_change_id=(g_has_checkpoint ? g_change_id : 0);

   ResetLastError();
   int received=ReadCalendarChanges(next_change_id,values);
   int calendar_error=GetLastError();
   if(received<0 || calendar_error!=0)
     {
      PrintFormat("CalendarValueLast failed. MQL5 error=%d; checkpoint was not advanced.",calendar_error);
      return;
     }

   // Per CalendarValueLast semantics, change_id=0 obtains the current
   // calendar database state. We intentionally do not mistake it for a
   // point-in-time historical backfill.
   if(!g_has_checkpoint)
     {
      if(!SaveCheckpoint(next_change_id))
        {
         Print("Calendar bridge could not persist its initial checkpoint.");
         return;
        }
      g_change_id=next_change_id;
      g_has_checkpoint=true;
      Print("Calendar bridge live checkpoint initialized; future changes will be ingested.");
      return;
     }

   if(received==0)
     {
      if(next_change_id!=g_change_id && SaveCheckpoint(next_change_id))
         g_change_id=next_change_id;
      return;
     }

   int total=ArraySize(values);
   for(int i=0;i<total;i++)
     {
      string payload;
      if(!BuildPayload(values[i],payload))
        {
         PrintFormat("Calendar value metadata lookup failed for value_id=%I64u; checkpoint was not advanced.",values[i].id);
         return;
        }
      if(!PostJson(payload))
        {
         // Earlier records in this batch may be retried. The API ingestion
         // path is idempotent for the same value/revision payload.
         PrintFormat("Calendar upload failed for value_id=%I64u; batch will be retried.",values[i].id);
         return;
        }
     }

   if(!SaveCheckpoint(next_change_id))
     {
      Print("Calendar batch uploaded, but checkpoint persistence failed; safe idempotent retry is expected.");
      return;
     }

   g_change_id=next_change_id;
   PrintFormat("Calendar bridge ingested %d change(s) and advanced its checkpoint.",total);
  }

//+------------------------------------------------------------------+
//| CalendarValueLast wrapper with optional filters                  |
//+------------------------------------------------------------------+
int ReadCalendarChanges(ulong &change_id,MqlCalendarValue &values[])
  {
   if(StringLen(CountryCodeFilter)==0 && StringLen(CurrencyFilter)==0)
      return(CalendarValueLast(change_id,values));
   if(StringLen(CountryCodeFilter)>0 && StringLen(CurrencyFilter)==0)
      return(CalendarValueLast(change_id,values,CountryCodeFilter,NULL));
   if(StringLen(CountryCodeFilter)==0 && StringLen(CurrencyFilter)>0)
      return(CalendarValueLast(change_id,values,NULL,CurrencyFilter));
   return(CalendarValueLast(change_id,values,CountryCodeFilter,CurrencyFilter));
  }

//+------------------------------------------------------------------+
//| Build the API DTO and retain source metadata in rawPayload       |
//+------------------------------------------------------------------+
bool BuildPayload(const MqlCalendarValue &value,string &payload)
  {
   MqlCalendarEvent event;
   ResetLastError();
   if(!CalendarEventById(value.event_id,event))
     {
      PrintFormat("CalendarEventById failed for event_id=%I64u. MQL5 error=%d",value.event_id,GetLastError());
      return(false);
     }

   MqlCalendarCountry country;
   ResetLastError();
   if(!CalendarCountryById(event.country_id,country))
     {
      PrintFormat("CalendarCountryById failed for country_id=%I64u. MQL5 error=%d",event.country_id,GetLastError());
      return(false);
     }

   if(value.time<=0)
      return(false);

   string currency=country.currency;
   StringToUpper(currency);
   string country_name=(StringLen(country.name)>0 ? country.name : country.code);
   string event_name=(StringLen(event.name)>0 ? event.name : event.event_code);
   string event_code=(StringLen(event.event_code)>0 ? event.event_code : StringFormat("event-%I64u",event.id));
   string source_event_id=StringFormat("mt5-value-%I64u",value.id);
   string event_type_id="mt5:"+event_code;
   string observed_at=FormatIsoUtc(TimeGMT());
   int server_utc_offset=ServerUtcOffsetSeconds();
   datetime scheduled_utc=(datetime)((long)value.time-server_utc_offset);
   string scheduled_at=FormatIsoUtc(scheduled_utc);
   if(StringLen(observed_at)==0 || StringLen(scheduled_at)==0)
      return(false);

   int revision=value.revision;
   if(revision<0)
      revision=0;

   string actual=JsonCalendarNumber(value.HasActualValue(),value.GetActualValue(),event.digits);
   string forecast=JsonCalendarNumber(value.HasForecastValue(),value.GetForecastValue(),event.digits);
   string previous=JsonCalendarNumber(value.HasPreviousValue(),value.GetPreviousValue(),event.digits);
   string revised=JsonCalendarNumber(value.HasRevisedValue(),value.GetRevisedValue(),event.digits);
   string reporting_period=(value.period>0 ? FormatDate(value.period) : "");

   payload="{";
   payload+="\"eventName\":"+JsonString(event_name)+",";
   payload+="\"country\":"+JsonString(country_name)+",";
   payload+="\"currency\":"+JsonString(currency)+",";
   payload+="\"scheduledAt\":"+JsonString(scheduled_at)+",";
   payload+="\"actual\":"+actual+",";
   payload+="\"forecast\":"+forecast+",";
   payload+="\"previous\":"+previous+",";
   payload+="\"revisedPrevious\":"+revised+",";
   payload+="\"unit\":"+JsonString(EnumToString(event.unit))+",";
   payload+="\"impactLevel\":"+JsonString(ImpactLevel(event.importance))+",";
   payload+="\"source\":\"mt5_calendar\",";
   payload+="\"sourceEventId\":"+JsonString(source_event_id)+",";
   payload+="\"eventTypeId\":"+JsonString(event_type_id)+",";
   if(StringLen(reporting_period)>0)
      payload+="\"reportingPeriod\":"+JsonString(reporting_period)+",";
   payload+="\"observedAt\":"+JsonString(observed_at)+",";
   if(value.HasActualValue())
      payload+="\"actualAvailableAt\":"+JsonString(observed_at)+",";
   payload+="\"revision\":"+IntegerToString(revision)+",";
   payload+="\"knowledgeMode\":\"live_observed\",";
   payload+="\"rawPayload\":{";
   payload+="\"calendarValueId\":"+JsonString(StringFormat("%I64u",value.id))+",";
   payload+="\"calendarEventId\":"+JsonString(StringFormat("%I64u",value.event_id))+",";
   payload+="\"calendarCountryId\":"+JsonString(StringFormat("%I64u",event.country_id))+",";
   payload+="\"eventCode\":"+JsonString(event_code)+",";
   payload+="\"eventType\":"+JsonString(EnumToString(event.type))+",";
   payload+="\"sector\":"+JsonString(EnumToString(event.sector))+",";
   payload+="\"frequency\":"+JsonString(EnumToString(event.frequency))+",";
   payload+="\"timeMode\":"+JsonString(EnumToString(event.time_mode))+",";
   payload+="\"importance\":"+JsonString(EnumToString(event.importance))+",";
   payload+="\"unit\":"+JsonString(EnumToString(event.unit))+",";
   payload+="\"multiplier\":"+JsonString(EnumToString(event.multiplier))+",";
   payload+="\"digits\":"+IntegerToString((int)event.digits)+",";
   payload+="\"impactType\":"+JsonString(EnumToString(value.impact_type))+",";
   payload+="\"sourceUrl\":"+JsonString(event.source_url)+",";
   payload+="\"scheduledAtTradeServer\":"+JsonString(FormatServerTime(value.time))+",";
   payload+="\"tradeServerUtcOffsetSeconds\":"+IntegerToString(server_utc_offset)+",";
   payload+="\"actualRaw\":"+JsonString(StringFormat("%I64d",value.actual_value))+",";
   payload+="\"forecastRaw\":"+JsonString(StringFormat("%I64d",value.forecast_value))+",";
   payload+="\"previousRaw\":"+JsonString(StringFormat("%I64d",value.prev_value))+",";
   payload+="\"revisedPreviousRaw\":"+JsonString(StringFormat("%I64d",value.revised_prev_value));
   payload+="}}";
   return(true);
  }

//+------------------------------------------------------------------+
//| Send UTF-8 JSON. Never log the credential or response body.      |
//+------------------------------------------------------------------+
bool PostJson(const string body)
  {
   uchar utf8[];
   char request[];
   char response[];
   string response_headers;
   int copied=StringToCharArray(body,utf8,0,WHOLE_ARRAY,CP_UTF8);
   if(copied<=1)
      return(false);
   ArrayResize(request,copied-1); // WebRequest requires char[], not uchar[].
   for(int i=0;i<copied-1;i++)
      request[i]=(char)utf8[i];

   string headers="Content-Type: application/json\r\nAccept: application/json\r\nx-internal-secret: "+BridgeSecret+"\r\n";
   ResetLastError();
   int status=WebRequest("POST",IngestUrl,headers,RequestTimeoutMs,request,response,response_headers);
   if(status<200 || status>=300)
     {
      PrintFormat("Calendar bridge HTTP request failed. status=%d MQL5 error=%d",status,GetLastError());
      if(status==-1)
         Print("Confirm that the URL origin is listed under Tools > Options > Expert Advisors > Allow WebRequest.");
      return(false);
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| Calendar importance to API impact level                         |
//+------------------------------------------------------------------+
string ImpactLevel(const ENUM_CALENDAR_EVENT_IMPORTANCE importance)
  {
   if(importance==CALENDAR_IMPORTANCE_HIGH)
      return("high");
   if(importance==CALENDAR_IMPORTANCE_MODERATE)
      return("medium");
   return("low");
  }

//+------------------------------------------------------------------+
//| MqlCalendarValue accessors already undo the 1e6 wire scaling.    |
//+------------------------------------------------------------------+
string JsonCalendarNumber(const bool available,const double value,const uint digits)
  {
   if(!available || !MathIsValidNumber(value))
      return("null");
   int precision=(int)digits;
   if(precision<0)
      precision=0;
   if(precision>12)
      precision=12;
   return(DoubleToString(value,precision));
  }

//+------------------------------------------------------------------+
//| Minimal JSON string encoder                                     |
//+------------------------------------------------------------------+
string JsonString(const string value)
  {
   string encoded="\"";
   int length=StringLen(value);
   for(int i=0;i<length;i++)
     {
      ushort code=StringGetCharacter(value,i);
      if(code==34)
         encoded+="\\\"";
      else if(code==92)
         encoded+="\\\\";
      else if(code==8)
         encoded+="\\b";
      else if(code==9)
         encoded+="\\t";
      else if(code==10)
         encoded+="\\n";
      else if(code==12)
         encoded+="\\f";
      else if(code==13)
         encoded+="\\r";
      else if(code<32)
         encoded+=StringFormat("\\u%04X",(int)code);
      else
         encoded+=StringSubstr(value,i,1);
     }
   return(encoded+"\"");
  }

//+------------------------------------------------------------------+
//| ISO helpers. Calendar datetimes are trade-server time in MT5.    |
//+------------------------------------------------------------------+
string FormatIsoUtc(const datetime value)
  {
   MqlDateTime parts;
   if(!TimeToStruct(value,parts))
      return("");
   return(StringFormat("%04d-%02d-%02dT%02d:%02d:%02dZ",parts.year,parts.mon,parts.day,parts.hour,parts.min,parts.sec));
  }

string FormatServerTime(const datetime value)
  {
   MqlDateTime parts;
   if(!TimeToStruct(value,parts))
      return("");
   return(StringFormat("%04d-%02d-%02dT%02d:%02d:%02d",parts.year,parts.mon,parts.day,parts.hour,parts.min,parts.sec));
  }

string FormatDate(const datetime value)
  {
   MqlDateTime parts;
   if(!TimeToStruct(value,parts))
      return("");
   return(StringFormat("%04d-%02d-%02d",parts.year,parts.mon,parts.day));
  }

int ServerUtcOffsetSeconds()
  {
   datetime server_now=TimeTradeServer();
   datetime utc_now=TimeGMT();
   if(server_now<=0 || utc_now<=0)
      return(0);
   // Round out small clock-estimation differences while preserving zones
   // with half-hour or quarter-hour offsets.
   return((int)(MathRound(((double)((long)server_now-(long)utc_now))/60.0)*60.0));
  }

//+------------------------------------------------------------------+
//| Only HTTPS or loopback cleartext is accepted                    |
//+------------------------------------------------------------------+
bool IsSafeIngestUrl(const string url)
  {
   if(StringFind(url,"https://")==0)
      return(true);
   if(url=="http://127.0.0.1" || StringFind(url,"http://127.0.0.1:")==0 || StringFind(url,"http://127.0.0.1/")==0)
      return(true);
   if(url=="http://localhost" || StringFind(url,"http://localhost:")==0 || StringFind(url,"http://localhost/")==0)
      return(true);
   if(url=="http://[::1]" || StringFind(url,"http://[::1]:")==0 || StringFind(url,"http://[::1]/")==0)
      return(true);
   return(false);
  }

//+------------------------------------------------------------------+
//| Durable checkpoint is account/server scoped                     |
//+------------------------------------------------------------------+
bool LoadCheckpoint(ulong &change_id)
  {
   int handle=FileOpen(CHECKPOINT_FILE,FILE_READ|FILE_CSV|FILE_ANSI,'\t');
   if(handle==INVALID_HANDLE)
      return(false);

   string saved_server=FileReadString(handle);
   string saved_login=FileReadString(handle);
   string saved_change_id=FileReadString(handle);
   FileClose(handle);

   string current_server=AccountInfoString(ACCOUNT_SERVER);
   string current_login=StringFormat("%I64d",AccountInfoInteger(ACCOUNT_LOGIN));
   long parsed=StringToInteger(saved_change_id);
   if(saved_server!=current_server || saved_login!=current_login || parsed<0)
      return(false);

   change_id=(ulong)parsed;
   return(true);
  }

bool SaveCheckpoint(const ulong change_id)
  {
   ResetLastError();
   int handle=FileOpen(CHECKPOINT_FILE,FILE_WRITE|FILE_CSV|FILE_ANSI,'\t');
   if(handle==INVALID_HANDLE)
     {
      PrintFormat("Calendar checkpoint open failed. MQL5 error=%d",GetLastError());
      return(false);
     }

   uint written=FileWrite(handle,
                          AccountInfoString(ACCOUNT_SERVER),
                          StringFormat("%I64d",AccountInfoInteger(ACCOUNT_LOGIN)),
                          StringFormat("%I64u",change_id));
   FileFlush(handle);
   FileClose(handle);
   return(written>0);
  }
